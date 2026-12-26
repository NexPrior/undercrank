#include <undercrank/tokenizer.hpp>
#include <nlohmann/json.hpp>
#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/utf8.h>
#include <array>
#include <fstream>
#include <queue>
#include <unordered_map>

namespace undercrank {
namespace {
void require(bool ok) {
    if (!ok) throw std::invalid_argument("malformed or unsupported Qwen tokenizer");
}
void check(UErrorCode error) {
    if (U_FAILURE(error)) throw std::runtime_error(u_errorName(error));
}
std::uint64_t key(int a,int b) { return (std::uint64_t(a)<<32)|std::uint32_t(b); }
constexpr auto pattern=R"re((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)re";
} // namespace

struct Tokenizer::Impl {
    struct Rule { int rank, token; };
    std::array<int,256> bytes;
    std::unordered_map<std::uint64_t,Rule> rules;
    std::vector<std::pair<std::string,int>> special;
    std::unique_ptr<icu::RegexPattern> split;
    const icu::Normalizer2* nfc;

    explicit Impl(const std::filesystem::path& path) {
        require(std::filesystem::file_size(path)<=64u<<20);
        auto json=nlohmann::json::parse(std::ifstream(path));
        const auto& m=json.at("model");
        const auto& pre=json.at("pre_tokenizer").at("pretokenizers");
        require(json.at("normalizer").at("type")=="NFC" && m.at("type")=="BPE" &&
                !m.at("byte_fallback").get<bool>() && m.at("dropout").is_null() &&
                pre.size()==2 && pre[0].at("pattern").at("Regex")==pattern &&
                pre[0].at("behavior")=="Isolated" && pre[0].at("invert")==false &&
                pre[1].at("type")=="ByteLevel" && pre[1].at("add_prefix_space")==false &&
                pre[1].at("use_regex")==false);
        UErrorCode error=U_ZERO_ERROR;
        nfc=icu::Normalizer2::getNFCInstance(error);
        split.reset(icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(pattern),0,error));
        check(error);
        for (const auto& t:json.at("added_tokens")) {
            require(t.at("single_word")==false && t.at("lstrip")==false &&
                    t.at("rstrip")==false && t.at("normalized")==false);
            auto name=t.at("content").get<std::string>();
            require(!name.empty() && special.size()<1024);
            special.emplace_back(name,t.at("id").get<int>());
        }
        const auto& vocab=m.at("vocab");
        auto id=[&](const std::string& word) {
            int i=vocab.at(word).get<int>();
            require(i>=0 && i<151936);
            return i;
        };
        int escape=256;
        for (int i=0;i<256;++i) {
            const bool printable=(i>=33 && i<=126) || (i>=161 && i<=172) || i>=174;
            std::string name;
            icu::UnicodeString(UChar32(printable ? i : escape++)).toUTF8String(name);
            bytes[i]=id(name);
        }
        int rank=0;
        rules.reserve(m.at("merges").size());
        for (const auto& entry:m.at("merges")) {
            const auto& line=entry.get_ref<const std::string&>();
            auto i=line.find(' ');
            require(i>0 && i!=line.npos && i+1<line.size());
            auto left=line.substr(0,i),right=line.substr(i+1);
            require(rules.emplace(key(id(left),id(right)),Rule{rank++,id(left+right)}).second);
        }
    }

    void bpe(const std::string& piece,std::vector<int>& output) const {
        struct Node { int prev,next,id; };
        struct Pair {
            int rank,left,right,token;
            bool operator<(const Pair& rhs) const {
                return rank!=rhs.rank ? rank>rhs.rank : left>rhs.left;
            }
        };
        std::vector<Node> nodes;
        int n=int(piece.size());
        nodes.reserve(n);
        for (int i=0;i<n;++i) nodes.push_back({i-1,i+1,bytes[static_cast<unsigned char>(piece[i])]});
        std::priority_queue<Pair> queue;
        auto push=[&](int i) {
            if (i<0 || nodes[i].next==n) return;
            int j=nodes[i].next;
            auto it=rules.find(key(nodes[i].id,nodes[j].id));
            if (it!=rules.end()) queue.push({it->second.rank,i,j,it->second.token});
        };
        for (int i=0;i<n;++i) push(i);
        while (!queue.empty()) {
            auto [rank,i,j,token]=queue.top();
            queue.pop();
            auto& a=nodes[i];
            auto& b=nodes[j];
            if (a.next!=j || b.id<0) continue;
            auto it=rules.find(key(a.id,b.id));
            if (it==rules.end() || it->second.rank!=rank) continue;
            a.id=token;
            a.next=b.next;
            b.id=b.next=-1;
            if (a.next<n) nodes[a.next].prev=i;
            push(a.prev);
            push(i);
        }
        for (int i=0;i<n;i=nodes[i].next) output.push_back(nodes[i].id);
    }

    void ordinary(std::string_view part,std::vector<int>& result) const {
        if (part.empty()) return;
        UErrorCode error=U_ZERO_ERROR;
        auto src=icu::UnicodeString::fromUTF8(icu::StringPiece(part.data(),int(part.size())));
        auto text=nfc->normalize(src,error);
        std::unique_ptr<icu::RegexMatcher> match(split->matcher(text,error));
        check(error);
        int offset=0;
        while (match->find(error)) {
            if (match->start(error)!=offset) throw std::runtime_error("tokenizer skipped input");
            offset=match->end(error);
            std::string piece;
            match->group(error).toUTF8String(piece);
            check(error);
            bpe(piece,result);
        }
        check(error);
        if (offset!=text.length()) throw std::runtime_error("tokenizer skipped suffix");
    }
};

Tokenizer::Tokenizer(const std::filesystem::path& path) : impl_(std::make_shared<Impl>(path)) {}

std::vector<int> Tokenizer::encode(std::string_view s) const {
    if (s.size()>4u<<20) throw std::length_error("prompt too long");
    for (int i=0;i<int(s.size());) {
        UChar32 scalar;
        U8_NEXT(s.data(),i,int(s.size()),scalar);
        if (scalar<0) throw std::invalid_argument("prompt must be valid UTF-8");
    }
    std::vector<int> result;
    std::size_t start=0;
    for (std::size_t i=0;i<s.size();) {
        int id=-1;
        std::size_t length=0;
        for (const auto& [name,index]:impl_->special) {
            if (name.size()>length && s.substr(i).starts_with(name)) {
                length=name.size();
                id=index;
            }
        }
        if (!length) { ++i; continue; }
        impl_->ordinary(s.substr(start,i-start),result);
        result.push_back(id);
        start=i+=length;
    }
    impl_->ordinary(s.substr(start),result);
    return result;
}
} // namespace undercrank
