#include <undercrank/generate.hpp>
#include <undercrank/video.hpp>
#include <undercrank/memory.hpp>
#include "../src/allocate.hpp"
#include "../src/routing.hpp"
#include "../src/prefetch.hpp"
#include "../src/staging.hpp"
#include "../src/video_rgb.hpp"
#include <undercrank/layout.hpp>
#include <array>
#include <undercrank/schedule.hpp>
#include <undercrank/weights.hpp>
#include <cmath>
#include <fstream>
#include <iostream>
#include <unistd.h>

using namespace undercrank;
void expect(bool ok) {
    if (!ok) throw std::runtime_error("test expectation failed");
}
template<typename F> void reject(F f) {
    try { f(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("invalid input accepted");
}

struct Fixture {
    char path[64] = "/tmp/uc-test-XXXXXX";
    Fixture() {
        int fd = mkstemp(path);
        if (fd < 0) throw std::runtime_error("mkstemp failed");
        close(fd);
    }
    ~Fixture() { unlink(path); }
    void save(std::string header, std::string payload) {
        std::ofstream file(path, std::ios::binary);
        std::uint64_t n = header.size();
        file.write(reinterpret_cast<const char*>(&n), 8);
        file << header << payload;
        if (!file) throw std::runtime_error("test file write failed");
    }
};

void check_shards() {
    namespace fs = std::filesystem;
    char temp[]="/tmp/uc-index-XXXXXX";
    if (!mkdtemp(temp)) throw std::runtime_error("mkdtemp failed");
    fs::path dir(temp);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() { std::error_code ec; fs::remove_all(dir,ec); }
    } cleanup{dir};
    Fixture a,b;
    a.save(R"({"model.language_model.layers.0.x":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}})","AB");
    b.save(R"({"model.visual.y":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}})","CD");
    fs::create_hard_link(a.path,dir/"a.safetensors");
    auto index=dir/"model.safetensors.index.json";
    std::ofstream(index) << R"({"weight_map":{"model.language_model.layers.0.x":"a.safetensors","model.visual.y":"b.safetensors"}})";
    reject([&]{ Checkpoint ck(dir); });
    fs::create_hard_link(b.path,dir/"b.safetensors");
    {
        Checkpoint ck(dir);
        expect(ck.original_text() && !ck.original_dit());
        expect(ck.at("model.layers.0.x").data[0]==std::byte{'A'});
        expect(ck.at("visual.y").data[1]==std::byte{'D'});
    }
    std::ofstream(index) << R"({"weight_map":{"model.visual.y":"a.safetensors"}})";
    reject([&]{ Checkpoint ck(dir); });
    std::ofstream(index) << R"({"weight_map":{"model.visual.y":"b.safetensors","missing":"b.safetensors"}})";
    reject([&]{ Checkpoint ck(dir); });
    std::ofstream(index) << R"({"weight_map":{"x":"../a.safetensors"}})";
    reject([&]{ Checkpoint ck(dir); });
    fs::remove(index);
    a.save(R"({"transformer_blocks.0.ff.net.0.proj.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}})","AB");
    std::ofstream(dir/"diffusion_pytorch_model.safetensors.index.json")
        << R"({"weight_map":{"transformer_blocks.0.ff.net.0.proj.weight":"a.safetensors"}})";
    Checkpoint ck(dir);
    expect(ck.original_dit() && ck.at("blocks.0.mlp.fc1.weight").data.size()==2);
    reject([&]{ ck.validate_h3(); });
}

void check_int8() {
    Fixture file;
    auto read=[&](std::string config, bool scalar) {
        int end=512+(scalar?4:8);
        std::string header=R"({"x.weight":{"dtype":"I8","shape":[2,256],"data_offsets":[0,512]},)"
            R"("x.weight_scale":{"dtype":"F32","shape":)" + std::string(scalar?"[]":"[2,1]") +
            R"(,"data_offsets":[512,)" + std::to_string(end) + R"(]},"x.comfy_quant":{"dtype":"U8","shape":[)" +
            std::to_string(config.size()) + R"(],"data_offsets":[)" + std::to_string(end) + "," +
            std::to_string(end+config.size()) + "]}}";
        file.save(header,std::string(end,'x')+config);
        return Checkpoint(file.path).at("x.weight").quant;
    };
    std::string row=R"({"format":"int8_tensorwise","convrot":false,"per_row":true})";
    std::string tensor=R"({"format":"int8_tensorwise"})";
    std::string rotated=R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})";
    expect(read(row,false)==Quant::int8_row);
    expect(read(tensor,true)==Quant::int8_tensor);
    expect(read(rotated,false)==Quant::int8_convrot);
    reject([&]{ read(row,true); });
    reject([&]{ read(tensor,false); });
    reject([&]{ read(rotated,true); });
    reject([&]{ read(R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":64})",false); });
}

int main() try {
    {
        DenoiseOptions o;
        auto select=[&]{return detail::routing(o,true,true,true,false,true);};
        o.steps=8; o.video_shift=6;
        o.adapters.push_back({"turbo",AdapterKind::ref_turbo_v11});
        for (auto mode:{Mode::reference, Mode::balanced, Mode::experimental}) {
            o.mode=mode;
            expect(!select().active());
        }
        o.mode=Mode::fast;
        expect(select().tau==1.3f && select().keep==0 && o.first_sparse_step()==2);
        for (int i=1;i<=8;++i) expect(!o.middle_sparse_step(i));
        o.sparse_middle_tau=1.5f;
        expect(select().tau==1.3f);
        for (int i=1;i<=8;++i) expect(o.middle_sparse_step(i)==(i>=4 && i<=7));
        o.steps=7; reject(select); o.steps=8;
        o.fast_sparse=false; reject(select); o.fast_sparse=true;
        reject([&]{detail::routing(o,true,false,true,false,true);});
        o.sparse_middle_tau=-1; reject(select);
        o.sparse_middle_tau=std::numeric_limits<float>::quiet_NaN(); reject(select);
        o.sparse_middle_tau=0;
        o.sparse_start_step=3; expect(select().active() && o.first_sparse_step()==3);
        o.sparse_start_step=2; expect(select().active() && o.first_sparse_step()==2);
        o.sparse_start_step=1; reject(select);
        o.sparse_start_step=4; reject(select);
        o.sparse_start_step=0;
        expect(!detail::routing(o,false,true,true,false,true).active());
        expect(!detail::routing(o,true,false,true,false,true).active());
        expect(!detail::routing(o,true,true,false,false,true).active());
        expect(!detail::routing(o,true,true,true,true,true).active());
        expect(!detail::routing(o,true,true,true,false,false).active());
        o.fast_sparse=false; expect(!select().active()); o.fast_sparse=true;
        o.attention=Attention::sage; expect(!select().active()); o.attention=Attention::automatic;
        o.steps=4; expect(!select().active()); o.steps=8;
        o.video_shift=12; expect(!select().active()); o.video_shift=6;
        o.adapters.clear(); expect(!select().active());
        o.sparse_start_step=2; expect(!select().active());
        o.sparse_tau=1.3f; reject(select);
        o.mode=Mode::experimental; expect(select().tau==1.3f && o.first_sparse_step()==2);
        o.sparse_start_step=0; expect(select().active() && o.first_sparse_step()==3);
        o.sparse_start_step=2;
        reject([&]{detail::routing(o,true,false,true,false,true);});
        o.sparse_keep_percent=20; reject(select);
        o.sparse_tau=0; reject(select);
        o.sparse_start_step=3; expect(select().keep==20);
        o.sparse_middle_tau=1.5f; reject(select);
    }
    check_int8();
    check_shards();
    {
        // Unaligned data offset, a partial final page, and multiple read-ahead windows.
        Fixture f;
        f.save(R"({"tensor":{"dtype":"BF16","shape":[1048577],"data_offsets":[0,2097154]}})",
               std::string(2097154,'a'));
        Checkpoint file(f.path);
        auto& t=file.at("tensor");
        expect(detail::advise_pages(t)==t.data.size());
        expect(t.data.front()==std::byte{'a'} && t.data.back()==std::byte{'a'});
        expect(detail::advise_pages(TensorView{})==0);
        std::vector<std::byte> dst(t.data.size()+1);
        detail::ParallelCopy copy;
        for (auto count:{t.data.size(),t.data.size()-1,std::size_t(3)}) {
            std::fill(dst.begin(),dst.end(),std::byte{0});
            copy.run(dst.data(),t.data.data(),count);
            expect(std::equal(dst.begin(),dst.begin()+count,t.data.begin()));
            expect(dst[count]==std::byte{0});
        }
    }
    // Inject allocation failures rather than exhausting the real device.
    auto allocate=[](std::size_t limit,bool pin_fail,Toggle graph,Toggle pinned) {
        return detail::allocate_stack({630,10,10,10,100,6},true,graph,pinned,
            [&](std::size_t i){ if (i==limit) throw AllocationFailure(false,100); },
            [&]{ if (pin_fail) throw AllocationFailure(true,100); });
    };
    constexpr auto automatic=Toggle::automatic;
    auto partial_stack=allocate(4,false,automatic,automatic);
    expect(partial_stack.resident==2 && partial_stack.slots==2 && partial_stack.streamed==4 && partial_stack.peak==420);
    auto sync=allocate(4,true,automatic,automatic);
    expect(sync.resident==3 && sync.slots==1 && sync.streamed==3 && sync.peak==420);
    expect(allocate(1,false,automatic,automatic).slots==1);
    expect(allocate(6,true,Toggle::on,automatic).resident==6);
    reject([&]{ allocate(0,false,automatic,automatic); });
    reject([&]{ allocate(4,true,automatic,Toggle::on); });
    reject([&]{ allocate(4,false,Toggle::on,automatic); });
    Geometry target{2,4,6,4};
    std::array tags{1,0,1};
    auto layout = pack(target,tags);
    expect(layout.rows()==23 && layout.audio[4]==7 && layout.video.front()==11);
    expect(layout.tags[1]==0 && layout.positions[7].w==layout.positions[13].w);
    expect(std::abs(layout.positions[17].t-(3+5.f/3))<1e-6);
    Reference begin{ReferenceKind::first,{1,4,6,0}}, end{ReferenceKind::last,{1,4,6,0}};
    auto lead=pack(target,tags,std::array{begin});
    auto tail=pack(target,tags,std::array{end});
    expect(lead.fixed_video==6 && tail.fixed_video==6 && lead.positions[3].t==3);
    expect(std::abs(tail.positions[3].t-29.f/3)<1.e-6 && tail.audio==lead.audio);
    auto fl = pack(target,tags,std::array{begin,end});
    expect(fl.fixed_video==12 && fl.fixed_audio==0 && fl.audio[0]==15);
    expect(fl.positions[3].t==fl.positions[23].t && std::abs(fl.positions[9].t-29.f/3)<1.e-6);
    Reference image{ReferenceKind::image,{1,2,2,0}};
    Reference sound{ReferenceKind::audio,{0,0,0,2}};
    Reference clip{ReferenceKind::video,{1,2,4,3}};
    auto ref = pack(target,tags,std::array{image,sound,clip});
    expect(ref.fixed_video==3 && ref.fixed_audio==10 && ref.video[1]==14 && ref.audio[0]==4);
    expect(ref.positions[8].t==6 && ref.positions[14].t==6 && ref.positions[16].t==9);
    reject([&]{ pack(target,tags,std::array{end,begin}); });
    reject([&]{ pack(target,tags,std::array{image,begin}); });
    reject([&]{ pack({2,4,7,4},tags); });
    reject([&]{ pack({1000000,2000000,2000000,1},tags); });
    reject([&]{ pack(target,std::array{2}); });
    expect(decoded_frames(1)==1 && decoded_frames(5)==17 && decoded_frames(7)==22);
    expect(decoded_frames(12)==39 && decoded_frames(52)==175);
    expect(detail::rgb_workspace_bytes({102,84,48})==174268416);
    expect(detail::rgb_workspace_bytes({7,16,16})==128u*1024*1024);
    reject([]{detail::rgb_workspace_bytes({102,84,48},{16,16});});
    reject([]{ decoded_frames(0); });
    auto full_grid=geometry(175,576,1024);
    expect(full_grid.frames==52 && full_grid.audio==292 && full_grid.width==64 && full_grid.height==36);
    reject([]{ geometry(175,575,1024); });
    reject([]{ geometry(174,576,1024); });
    Fixture file;
    std::string x = R"("x":{"dtype":"U8","shape":[2],"data_offsets":[0,2]})";
    file.save("{" + x + "}", "AB");
    {
        Checkpoint ck(file.path);
        expect(ck.at("x").data.size() == 2 && ck.at("x").data[1] == std::byte{'B'});
        reject([&]{ ck.validate_pruned_h3(); });
    }
    auto bad = [&](std::string header, std::string payload) {
        file.save(header, payload);
        reject([&]{ Checkpoint ck(file.path); });
    };
    bad("{" + x + "," + x + "}", "AB");
    bad("{" + x + "}", "A");
    bad("{" + x + "}", "ABX");
    bad("{" + x + R"(,"y":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}})", "AB");
    bad(R"({"w":{"dtype":"F32","shape":[4611686018427387904],"data_offsets":[0,0]}})", "");
    bad(R"({"w":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}})", "AB");
    bad(R"({"u.weight":{"dtype":"I8","shape":[1,2],"data_offsets":[0,2]}})", "AB");
    auto full = plan_residency({100,10,10,20,10,6}, true);
    expect(full.slots == 0 && full.resident == 6 && full.peak == 90);
    auto partial = plan_residency({99,10,10,20,10,6}, true);
    expect(partial.slots == 2 && partial.resident == 3 && partial.streamed == 3 && partial.peak == 80);
    auto one = plan_residency({50,10,10,20,10,6}, true);
    expect(one.slots == 1 && one.resident == 0 && one.streamed == 6);
    reject([]{ (void)plan_residency({49,10,10,20,10,6}, false); });
    reject([]{ (void)plan_residency({SIZE_MAX,1,SIZE_MAX,0,10,6}, false); });
    for (auto shift : {3.f, 6.f, 12.f}) {
        for (auto n : {1u, 4u, 8u, 24u, 36u, 49u}) {
            auto steps = schedule(n, shift);
            expect(steps.size() == n && steps.front().time() == 0.f && steps.back().next == 0.f);
            for (unsigned i = 0; i < n; ++i) {
                double b = double(n - i) / n;
                expect(std::abs(steps[i].sigma - shift*b/(1+(shift-1)*b)) < 2e-7);
            }
        }
    }
    reject([]{ schedule(0, 3); });
    reject([]{ schedule(8, NAN); });
    std::cout << "checkpoint, residency and Euler grid checks passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
