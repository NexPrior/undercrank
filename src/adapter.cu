#include "adapter.cuh"
#ifdef UC_SM120
#include "turbo_sm120.cuh"
#endif
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cctype>
#include <sstream>

namespace undercrank {
namespace {
using namespace detail;
struct Target { const char* name; int matrix,in,out,offset; };
constexpr Target targets[]={
    {"attn.to_q",0,D,A,0},{"attn.to_k",0,D,A,A},{"attn.to_v",0,D,A,2*A},
    {"attn.to_out.0",1,A,D,0},{"ff.net.0.proj",2,D,2*F,0},{"ff.net.2",3,F,D,0}
};
void require(bool ok,const std::string& reason) {
    if (!ok) throw std::invalid_argument("H3 LoRA: "+reason);
}
template<class Visit>
AdapterInfo walk(const Adapter& a,const Checkpoint& file,Visit visit) {
    bool turbo=a.kind==AdapterKind::ref_turbo_v11;
    require(turbo || a.kind==AdapterKind::ordinary || a.kind==AdapterKind::confirmed_ordinary,"unsupported adapter type");
    require(std::isfinite(a.strength) && std::isfinite(a.alpha) && a.alpha>=0,"bad strength or alpha");
    auto meta=[&](std::string key) {
        auto i=file.metadata().find(key);
        return i==file.metadata().end() ? std::string{} : i->second;
    };
    auto format=meta("key_format");
    require(format=="minimax-h3-diffusers" || (!turbo && format.empty()),"unsupported key format");
    float alpha=a.alpha;
    bool distill_layout=format=="minimax-h3-diffusers";
    if (!meta("alpha").empty()) {
        auto s=meta("alpha");
        float value=0;
        auto r=std::from_chars(s.data(),s.data()+s.size(),value);
        require(r.ec==std::errc{} && r.ptr==s.data()+s.size() && std::isfinite(value) && value>0,"invalid file alpha");
        if (turbo) require(value==8,"expected alpha 8");
        distill_layout&=value==8;
        if (!alpha) alpha=value;
    } else {
        require(!turbo,"missing distillation alpha");
        distill_layout=false;
    }
    require(!turbo || alpha==8,"incorrect distillation alpha");
    AdapterInfo info{};
    for (int i=0;i<52;++i) for (auto target:targets) {
        auto key=(i<50 ? "transformer_blocks." : "token_refiner.refiner_blocks.")+
                 std::to_string(i%50)+"."+target.name+".lora_";
        bool found=false;
        for (auto suffix:{".default.weight",".weight"}) {
            std::string down=key+"A"+suffix,up=key+"B"+suffix;
            if (!file.tensors().contains(down) && !file.tensors().contains(up)) continue;
            require(!found && file.tensors().contains(down) && file.tensors().contains(up),"duplicate or incomplete "+key);
            found=true;
            const auto &d=file.at(down), &u=file.at(up);
            require(d.shape.size()==2 && u.shape.size()==2 && d.dtype=="BF16" && u.dtype=="BF16" &&
                    d.shape[1]==std::size_t(target.in) && u.shape[0]==std::size_t(target.out) &&
                    d.shape[0]==u.shape[1] && d.shape[0]>0 && d.shape[0]<=1024 &&
                    (!turbo || d.shape[0]==128),"bad rank, dimensions or type: "+key);
            int rank=int(d.shape[0]);
            distill_layout&=rank==128;
            float factor=a.strength*(alpha ? alpha/rank : 1.f);
            require(std::isfinite(factor),"invalid scale");
            visit(i,target,d,u,rank,factor);
            ++info.projections;
            info.device_bytes+=d.data.size()+u.data.size();
        }
        require(!turbo || found,"missing "+key);
    }
    require(info.projections && file.tensors().size()==std::size_t(2*info.projections),"unexpected or missing keys");
    require(a.kind!=AdapterKind::ordinary || !distill_layout || info.projections!=312,
            "ambiguous 312-projection rank-128 alpha-8 layout: choose ref_turbo_v11 or confirmed_ordinary");
    return info;
}
} // namespace

AdapterInfo inspect_adapter(const Adapter& a) {
    return walk(a,Checkpoint(a.path),[](auto&&...){});
}

bool has_baked_turbo(const Checkpoint& model) {
    bool positive=false,negative=false,unknown=false;
    for (auto& [key,value]:model.metadata()) {
        if (key!="lora_baked" && key!="modelspec.title" && key!="variant") continue;
        auto name=value;
        for (char& c:name) {
            c=char(std::tolower(static_cast<unsigned char>(c)));
            if (!std::isalnum(static_cast<unsigned char>(c))) c=' ';
        }
        std::string previous;
        std::istringstream words(name);
        bool turbo=false;
        for (std::string word;words>>word;previous=word) {
            if ((word=="turbo" || word.starts_with("turbofusion") || word.starts_with("turbo8")) &&
                previous!="non" && previous!="no" && previous!="not") turbo=true;
        }
        positive|=turbo;
        if (key=="lora_baked" && !turbo) {
            auto first=value.find_first_not_of(" \t\r\n");
            if (first==std::string::npos) continue;
            auto flag=name.substr(first,value.find_last_not_of(" \t\r\n")-first+1);
            if (flag=="0" || flag=="false" || flag=="no" || flag=="off" || flag=="none") negative=true;
            else if (flag=="1" || flag=="true" || flag=="yes" || flag=="on") positive=true;
            else unknown=true;
        }
    }
    require(!(negative && positive),"conflicting Turbo metadata");
    require(!unknown || positive,"unrecognized lora_baked metadata");
    return positive;
}

namespace detail {
void remove_disabled(std::vector<Adapter>& adapters) {
    std::erase_if(adapters,[](const Adapter& a) {
        if (a.strength!=0) return false;
        inspect_adapter(a);
        return true;
    });
}
void validate_adapter(const Adapter& a,const Checkpoint& file) {
    walk(a,file,[](auto&&...){});
}
Adapters::Adapters(std::span<const Adapter> files,bool baked,int rows,cudaStream_t stream,
                   std::span<const std::unique_ptr<Checkpoint>> prepared) {
    require(prepared.empty() || prepared.size()==files.size(),"prepared adapter count mismatch");
    std::size_t max_rank=0;
    for (std::size_t j=0;j<files.size();++j) {
        const auto& a=files[j];
        for (std::size_t k=0;k<j;++k)
            require(!std::filesystem::equivalent(a.path,files[k].path),"duplicate adapter");
        if (a.kind==AdapterKind::ref_turbo_v11) require(!baked,"distillation already applied");
        std::unique_ptr<Checkpoint> local;
        if (prepared.empty()) {
            local=std::make_unique<Checkpoint>(a.path);
            validate_adapter(a,*local);
        }
        const auto& file=local ? *local : *prepared[j];
        if (a.kind==AdapterKind::ref_turbo_v11) baked=true;
        auto copy=[&](const TensorView& v,bool swap) {
            Buffer<BF> result(v.data.size()/2);
            int pieces=swap?2:1;
            for (int p=0;p<pieces;++p) {
                auto n=v.data.size()/pieces;
                check_cuda(cudaMemcpyAsync(result.data()+p*n/2,v.data.data()+(pieces-p-1)*n,n,
                    cudaMemcpyHostToDevice,stream),"adapter upload");
            }
            return result;
        };
        walk(a,file,[&](int i,Target t,const TensorView& d,const TensorView& u,int rank,float factor) {
            // Diffusers FC1 returns [value, gate]. H3 uses [gate, value].
            layers[i][t.matrix].push_back({copy(d,false),copy(u,t.matrix==2),t.offset,t.out,t.in,rank,factor});
            max_rank=std::max(max_rank,std::size_t(rank));
        });
        check_cuda(cudaStreamSynchronize(stream),"adapter upload completion");
    }
    // Tiled FC1 needs all low-rank results for this layer concurrently.
    for (const auto& layer:layers) {
        std::size_t ranks=0;
        for (const auto& d:layer[2]) ranks+=d.rank;
        max_rank=std::max(max_rank,ranks);
    }
    scratch=Buffer<BF>(std::size_t(rows)*max_rank);
}

bool turbo_swiglu(const Matmul& m,const Delta& d,const BF* reduced,const BF* wide,BF* out,int rows) {
#ifdef UC_SM120
    if (m.int8_fusion && d.rank==128 && d.width==2*F && d.input==D &&
        d.offset==0 && rows>0 && rows<=65535*64) {
        sm120::turbo_swiglu<<<dim3(F/32,(rows+63)/64),128,0,m.stream>>>(
            reduced,d.up.data(),wide,out,rows,d.scale);
        check_cuda(cudaGetLastError(),"Turbo FC1 expansion and SwiGLU");
        return true;
    }
#endif
    return false;
}

static void reduce(Matmul& m,const Delta& d,const BF* x,BF* tmp,int rows) {
    const float one=1,zero=0;
    blas(cublasGemmEx(m.handle,CUBLAS_OP_T,CUBLAS_OP_N,d.rank,rows,d.input,
        &one,d.down.data(),CUDA_R_16BF,d.input,x,CUDA_R_16BF,d.input,&zero,tmp,
        CUDA_R_16BF,d.rank,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT),"LoRA down");
}

static void expand(Matmul& m,const Delta& d,const BF* tmp,BF* y,int rows,int stride) {
    const float one=1;
    require(d.offset+d.width<=stride,"bad output extent");
    blas(cublasGemmEx(m.handle,CUBLAS_OP_T,CUBLAS_OP_N,d.width,rows,d.rank,
        &d.scale,d.up.data(),CUDA_R_16BF,d.rank,tmp,CUDA_R_16BF,d.rank,&one,
        y+d.offset,CUDA_R_16BF,stride,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT),"LoRA add");
}

void Adapters::apply(Matmul& m,int layer,int matrix,const BF* x,BF* y,int rows,int stride) const {
    for (const auto& d:layers.at(layer).at(matrix)) {
        require(std::size_t(rows)*d.rank<=scratch.size(),"bad scratch extent");
        reduce(m,d,x,scratch.data(),rows);
        expand(m,d,scratch.data(),y,rows,stride);
    }
}

// Keep the full row count for the long reduction. Changing that dimension
// can change the cuBLAS reduction order before the BF16 intermediate.
void Adapters::prepare_fc1(Matmul& m,int layer,const BF* x,int rows) const {
    std::size_t offset=0;
    for (const auto& d:layers.at(layer)[2]) {
        auto size=std::size_t(rows)*d.rank;
        require(offset+size<=scratch.size(),"bad FC1 scratch extent");
        reduce(m,d,x,scratch.data()+offset,rows);
        offset+=size;
    }
}

void Adapters::add_fc1(Matmul& m,int layer,BF* y,int rows,int first,int count,int stride) const {
    std::size_t offset=0;
    require(first>=0 && count>0 && first<=rows-count,"bad FC1 tile");
    for (const auto& d:layers.at(layer)[2]) {
        auto size=std::size_t(rows)*d.rank;
        require(offset+size<=scratch.size(),"bad FC1 scratch extent");
        expand(m,d,scratch.data()+offset+std::size_t(first)*d.rank,y,count,stride);
        offset+=size;
    }
}
} // namespace detail
} // namespace undercrank
