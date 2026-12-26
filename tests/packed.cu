#include "../src/block.cuh"
#include "../src/graph.cuh"
#include "../src/step_inputs.cuh"
#include <iostream>

using namespace undercrank;
using namespace undercrank::detail;

namespace {
__global__ void fill(BF* wide,BF* gamma,float* freq,Position* pos,int n,unsigned seed=0) {
    for (unsigned i=blockIdx.x*256+threadIdx.x;i<unsigned(n)*3*A;i+=gridDim.x*256) {
        unsigned v=(i+seed)*2654435761u;
        v=(v^(v>>16))*1597334677u;
        wide[i]=BF(float(int(v))*0x1p-31f);
        if (i<2*K) gamma[i]=BF(.5f+float(i%17)/16.f);
        if (i<16) freq[i]=1.f/(i+1);
        if (i<unsigned(n)) pos[i]={float(i/16),float(i%16),float(i%9)};
    }
}

__global__ void compare(const unsigned char* a,const unsigned char* b,std::size_t bytes,int* mismatch,int slot) {
    for (std::size_t i=blockIdx.x*256+threadIdx.x;i<bytes;i+=gridDim.x*256)
        if (a[i]!=b[i]) atomicExch(mismatch+slot,1);
}

// A uniform attention distribution makes every omitted block worth 64
// rows. Use different values in the protected prefix and video suffix.
__global__ void uniform_input(BF* wide,int n) {
    for (int i=blockIdx.x*256+threadIdx.x;i<n*A;i+=gridDim.x*256) {
        auto row=wide+std::size_t(i/A)*3*A+i%A;
        row[0]=row[A]=BF(0.f);
        row[2*A]=BF(i/A<2017 ? 1.f : 0.f);
    }
}
__global__ void check_sparse(const BF* ref,const BF* out,int n,int* flags,bool exact,bool variable) {
    for (int i=blockIdx.x*256+threadIdx.x;i<n*A;i+=gridDim.x*256) {
        float a=float(ref[i]),b=float(out[i]);
        bool protected_row=i/A<2048 || i/A>=n/128*128;
        if(!isfinite(b) || (a!=b && (exact || protected_row || (!variable && fabsf(a-b)>.001f))))
            atomicExch(flags,1);
    }
}

__global__ void projection_input(BF* x,unsigned rows,unsigned char* w,int width,unsigned seed) {
    for (unsigned i=blockIdx.x*256+threadIdx.x;i<rows*D;i+=gridDim.x*256) {
        unsigned v=(i+seed)*2654435761u;
        x[i]=BF(float(int(v^(v>>12)))*0x1p-31f);
        if (i<D*width) w[i]=((v>>16)&0x80u) | ((v>>1)%64u);
    }
}

__global__ void reference_peak(const BF* x,int n,float* peak) {
    float m=0;
    for (int i=blockIdx.x*256+threadIdx.x;i<n;i+=gridDim.x*256)
        m=fmaxf(m,fabsf(float(x[i])));
    atomicMax(reinterpret_cast<int*>(peak),__float_as_int(m));
}

void verify_projection(Stream& s,int width) {
    constexpr int rows=32209, padded=32224;
    Matmul mm(s);
    const bool& checked=width==3*A ? mm.qkv_checked : mm.fc1_checked;
    mm.reserve(rows,D,width,0);
    Buffer<BF> input(rows*D),ref(padded*width),got(ref.size());
    Buffer<unsigned char> weights(D*width);
    Buffer<float> scale(1);
    Buffer<int> mismatch(1);
    Matrix w{weights.data(),scale.data(),width,D,Quant::fp8};
    float gain=1.f/256;
    check_cuda(cudaMemcpyAsync(scale.data(),&gain,4,cudaMemcpyHostToDevice,s),"weight scale");
    Graph graph;
    for (unsigned seed : {1u,11u}) {
        projection_input<<<4096,256,0,s>>>(input.data(),rows,weights.data(),width,seed);
        check_cuda(cudaGetLastError(),"projection input");
        // The default path computes the same maximum needed by the fused call.
        project(mm,w,input.data(),ref.data(),rows,false);
        if (seed==1 && checked) throw std::runtime_error("unexpected tuning");
        graph.run(s,[&]{project(mm,w,input.data(),got.data(),rows,true);});
        check_cuda(cudaMemsetAsync(mismatch.data(),0,sizeof(int),s),"reset mismatch");
        compare<<<4096,256,0,s>>>(reinterpret_cast<const unsigned char*>(ref.data()),
            reinterpret_cast<const unsigned char*>(got.data()),ref.bytes(),mismatch.data(),0);
        int bad;
        check_cuda(cudaMemcpyAsync(&bad,mismatch.data(),sizeof(int),cudaMemcpyDeviceToHost,s),"projection flags");
        s.sync();
        if (bad || !checked) throw std::runtime_error("projection graph mismatch");
    }
    std::cout<<"width="<<width<<" tuned="<<(width==3*A ? mm.qkv_selected : mm.fc1_selected)<<" identical_bytes="<<ref.bytes()<<" graph_replays=2\n";
}

__global__ void video_data(BF* buffer,int n,unsigned seed) {
    for (unsigned i=blockIdx.x*256+threadIdx.x;i<n;i+=gridDim.x*256) {
        unsigned v=(i+seed)*2654435761u;
        buffer[i]=BF(float(int(v^(v>>12)))*0x1p-31f);
    }
}

void verify_int8_qkv(Stream& s) {
    // Both calls fit the activation buffer without unpack scratch. The
    // unsplit sequence uses 1024-row tiles, each half uses 8192-row tiles.
    constexpr int n=96*1024+1, half=n/2, width=3*A;
    Matmul mm(s);
    mm.reserve(n,F,2*F,0);
    mm.scratch=Buffer<std::byte>();
    Buffer<BF> input(std::size_t(n)*D),got(std::size_t(n)*width),ref(got.size());
    Buffer<unsigned char> weights(std::size_t(width)*D);
    Buffer<float> scale(width);
    Buffer<int> error(1);
    projection_input<<<4096,256,0,s>>>(input.data(),n,weights.data(),width,17);
    check_cuda(cudaMemsetAsync(scale.data(),0x3c,scale.bytes(),s),"INT8 scales");
    Matrix w{weights.data(),scale.data(),width,D,Quant::int8_convrot};
    project(mm,w,input.data(),got.data(),n);
    project(mm,w,input.data(),ref.data(),half);
    project(mm,w,input.data()+half*D,ref.data()+half*width,n-half);
    check_cuda(cudaMemsetAsync(error.data(),0,error.bytes(),s),"clear QKV flag");
    compare<<<4096,256,0,s>>>(reinterpret_cast<const unsigned char*>(ref.data()),
        reinterpret_cast<const unsigned char*>(got.data()),ref.bytes(),error.data(),0);
    int bad;
    check_cuda(cudaMemcpyAsync(&bad,error.data(),sizeof(int),cudaMemcpyDeviceToHost,s),"read QKV flag");
    s.sync();
    if (bad) throw std::runtime_error("INT8 QKV tiling mismatch");
    std::cout<<"int8_qkv identical_bytes="<<ref.bytes()<<'\n';
}

__global__ void turbo_data(BF* x,int n,unsigned seed) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i<n) {
        unsigned v=(i+seed)*2654435761u;
        x[i]=BF(float(int(v^(v>>12)))*0x1p-31f);
    }
}
__global__ void reference_swiglu(const BF* x,BF* result,int n) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i<n) {
        int j=i+(i/F)*F;
        float a=float(x[j]);
        result[i]=BF(a/(1.f+expf(-a)))*x[j+F];
    }
}
void verify_turbo(Stream& s) {
    Matmul mm(s);
    mm.enable_int8_fusion();
    if (!mm.int8_fusion) return;
    constexpr int rows=1025;
    Delta d{Buffer<BF>(0),Buffer<BF>(2*F*128),0,2*F,D,128,0.125f};
    Buffer<BF> reduced(rows*128),wide(rows*2*F),expect(rows*F),got(rows*F);
    Buffer<int> error(1);
    auto launch=[&] {return turbo_swiglu(mm,d,reduced.data(),wide.data(),got.data(),rows);};
    if (launch()) throw std::runtime_error("unexpected Turbo scale");
    d.scale=0.0625f;
    Graph g;
    for (unsigned seed:{11u,93u}) {
        auto fill=[&](Buffer<BF>& b,unsigned k) {
            turbo_data<<<(b.size()+255)/256,256,0,s>>>(b.data(),b.size(),seed+k);
        };
        fill(reduced,1);
        fill(d.up,3);
        fill(wide,7);
        check_cuda(cudaMemsetAsync(got.data(),255,got.bytes(),s),"poison Turbo output");
        g.run(s,[&] {if (!launch()) throw std::runtime_error("Turbo path not selected");});
        float one=1.f;
        blas(cublasGemmEx(mm.handle,CUBLAS_OP_T,CUBLAS_OP_N,2*F,rows,128,
            &d.scale,d.up.data(),CUDA_R_16BF,128,reduced.data(),CUDA_R_16BF,128,&one,
            wide.data(),CUDA_R_16BF,2*F,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT),"reference Turbo");
        reference_swiglu<<<(expect.size()+255)/256,256,0,s>>>(wide.data(),expect.data(),expect.size());
        check_cuda(cudaMemsetAsync(error.data(),0,error.bytes(),s),"reset Turbo error");
        compare<<<4096,256,0,s>>>(reinterpret_cast<const unsigned char*>(expect.data()),
            reinterpret_cast<const unsigned char*>(got.data()),got.bytes(),error.data(),0);
        int bad;
        check_cuda(cudaMemcpyAsync(&bad,error.data(),sizeof(int),cudaMemcpyDeviceToHost,s),"Turbo flag");
        s.sync();
        if (bad) throw std::runtime_error("Turbo expansion and SwiGLU mismatch");
    }
    std::cout<<"turbo_swiglu identical_bytes="<<got.bytes()<<" graph_replays=2\n";
}

void verify_fused_int8(Stream& s,int width) {
    // Two replays with updated weights, a full set of TMA tiles and
    // a short cuBLAS tail. No separate unpack scratch is available.
    constexpr int rows=32769;
    Matmul mm(s);
    mm.reserve(96*1024,F,2*F,0);
    mm.scratch=Buffer<std::byte>();
    mm.enable_int8_fusion();
    if (!mm.int8_fusion) return;
    Buffer<BF> input(std::size_t(rows)*D),got(std::size_t(rows)*width),ref(got.size());
    Buffer<unsigned char> weights(std::size_t(width)*D);
    Buffer<float> scale(width);
    Buffer<int> error(1);
    std::vector<float> scales(width);
    for (int i=0;i<width;++i) scales[i]=float(i%19+1)*0.00137f;
    check_cuda(cudaMemcpyAsync(scale.data(),scales.data(),scale.bytes(),cudaMemcpyHostToDevice,s),"INT8 scales");
    Matrix w{weights.data(),scale.data(),width,D,Quant::int8_convrot};
    Graph g;
    for (unsigned seed:{29u,71u}) {
        projection_input<<<4096,256,0,s>>>(input.data(),rows,weights.data(),width,seed);
        mm.int8_fusion=false;
        project(mm,w,input.data(),ref.data(),rows);
        mm.int8_fusion=true;
        check_cuda(cudaMemsetAsync(got.data(),0xff,got.bytes(),s),"poison INT8 result");
        g.run(s,[&]{project(mm,w,input.data(),got.data(),rows);});
        check_cuda(cudaMemsetAsync(error.data(),0,error.bytes(),s),"clear INT8 flag");
        compare<<<4096,256,0,s>>>(reinterpret_cast<const unsigned char*>(ref.data()),
            reinterpret_cast<const unsigned char*>(got.data()),ref.bytes(),error.data(),0);
        int bad;
        check_cuda(cudaMemcpyAsync(&bad,error.data(),sizeof(int),cudaMemcpyDeviceToHost,s),"INT8 flag");
        s.sync();
        if (bad) throw std::runtime_error("fused INT8 graph mismatch");
    }
    std::cout<<"int8_fused width="<<width<<" identical_bytes="<<ref.bytes()<<" graph_replays=2\n";
}

void verify_video_projection(Stream& s) {
    constexpr int rows=1797,in=2048,out=16384;
    Matmul mm(s);
    VideoFC1 plan;
    Buffer<BF> x(rows*in),w(in*out),bias(out),ref(rows*out),got(ref.size());
    Buffer<int> mismatch(1);
    for (unsigned seed : {1u,17u}) {
        video_data<<<4096,256,0,s>>>(w.data(),w.size(),seed);
        video_data<<<4096,256,0,s>>>(x.data(),x.size(),seed+3);
        video_data<<<64,256,0,s>>>(bias.data(),out,seed+7);
        check_cuda(cudaGetLastError(),"video projection input");
        biased_bf16(mm,w.data(),bias.data(),x.data(),ref.data(),rows,in,out);
        biased_bf16(mm,w.data(),bias.data(),x.data(),got.data(),rows,in,out,&plan);
        check_cuda(cudaMemsetAsync(mismatch.data(),0,sizeof(int),s),"reset mismatch");
        compare<<<4096,256,0,s>>>(reinterpret_cast<const unsigned char*>(ref.data()),
            reinterpret_cast<const unsigned char*>(got.data()),ref.bytes(),mismatch.data(),0);
        int bad;
        check_cuda(cudaMemcpyAsync(&bad,mismatch.data(),sizeof(int),cudaMemcpyDeviceToHost,s),"video flags");
        s.sync();
        if (bad || !plan.checked) throw std::runtime_error("video FC1 mismatch");
    }
    std::cout<<"video_fc1="<<plan.selected<<" identical_bytes="<<ref.bytes()<<'\n';
}

void verify_controls(Stream& s) {
    PackedLayout p{};
    p.tags={0,1,0,2,2,0};
    p.video={2,5}; p.audio={3,4};
    p.fixed_audio=p.fixed_video=1;
    auto kinds=row_kinds(p);
    Buffer<unsigned char> keys(kinds.size());
    Buffer<int> ids(kinds.size());
    Buffer<float> times(32);
    Buffer<StepInputs> table(1);
    check_cuda(cudaMemcpyAsync(keys.data(),kinds.data(),keys.bytes(),cudaMemcpyHostToDevice,s),"kinds");
    Graph graph;
    for (auto [tv,ta]:{std::pair{0.f,0.f},std::pair{.25f,.75f},std::pair{.875f,.5f}}) {
        StepInputs step;
        auto levels=step_levels(p,tv,ta,.75f);
        step_ids(step,p,levels,tv,ta,.75f);
        for (int j=0;j<32;++j) step.curves[j]=tv+j;
        check_cuda(cudaMemcpyAsync(table.data(),&step,sizeof(step),cudaMemcpyHostToDevice,s),"controls");
        graph.run(s,[&]{select_step<<<1,256,0,s>>>(keys.data(),6,table.data(),ids.data(),times.data());});
        int got[6]; float curves[32];
        check_cuda(cudaMemcpyAsync(got,ids.data(),ids.bytes(),cudaMemcpyDeviceToHost,s),"read ids");
        check_cuda(cudaMemcpyAsync(curves,times.data(),times.bytes(),cudaMemcpyDeviceToHost,s),"read times");
        s.sync();
        float expected[]={tv,tv,std::max(tv,.75f),1.f,ta,tv};
        for (int i=0;i<6;++i) {
            auto index=std::find(levels.begin(),levels.end(),expected[i])-levels.begin();
            if (got[i]!=index*3+p.tags[i]) throw std::runtime_error("step id mismatch");
        }
        if (!std::equal(curves,curves+32,step.curves)) throw std::runtime_error("time vector mismatch");
    }
}

void verify(Stream& s,int n,bool compact=false) {
    BlockWorkspace ws(n,1,s,compact);
    if (compact && (ws.temp.data()+ws.temp.size()!=ws.wide.data()+ws.wide.size() ||
        ws.wide.size()<std::size_t(n)*3*A || ws.temp.size()<std::size_t(n)*F))
        throw std::runtime_error("compact workspace bounds");
    ws.fuse=true;
    ws.enable_sage();
    SagePlan ref(n);
    auto& test=*ws.sage;
    if (test.q.data()!=ws.mm.quantized.data() || test.k.data()!=test.q.data()+test.q.size() ||
        test.owned.size()!=(test.v.size()>ws.norm.bytes() ? test.v.size() : 0))
        throw std::runtime_error("incorrect attention storage");
    Buffer<Position> pos(n);
    Buffer<float> freq(16);
    Buffer<BF> gamma(2*K),expected(std::size_t(n)*A);
    BlockInputs in{pos.data(),nullptr,nullptr,freq.data(),1};
    auto run=[&](bool tracing,SagePlan& plan,BF* out) {
        fill<<<4096,256,0,s>>>(ws.wide.data(),gamma.data(),freq.data(),pos.data(),n);
        bool prepared=ws.prepare_qk(n,gamma.data(),gamma.data()+K,in,true,tracing);
        if (prepared==tracing) throw std::runtime_error("wrong preparation path");
        plan.run(ws.wide.data(),out,s,prepared);
    };
    run(true,ref,expected.data());
    run(false,test,ws.temp.data());
    const char* names[]={"Q","K","V","qs","ks","vs","mean","output"};
    int flags[8]={};
    Buffer<int> errors(8);
    check_cuda(cudaMemsetAsync(errors.data(),0,errors.bytes(),s),"clear");
    int slot=0;
    auto same=[&](const auto& a,const auto& b) {
        compare<<<4096,256,0,s>>>(reinterpret_cast<const unsigned char*>(a.data()),
            reinterpret_cast<const unsigned char*>(b.data()),a.size()*sizeof(*a.data()),errors.data(),slot++);
    };
    same(ref.q,test.q); same(ref.k,test.k); same(ref.v,test.v);
    same(ref.qs,test.qs); same(ref.ks,test.ks); same(ref.vs,test.vs);
    same(ref.mean,test.mean); same(expected,ws.temp);
    check_cuda(cudaMemcpyAsync(flags,errors.data(),sizeof(flags),cudaMemcpyDeviceToHost,s),"read flags");
    s.sync();
    for (int i=0;i<slot;++i)
        if (flags[i]) throw std::runtime_error(std::to_string(n)+" rows mismatch in "+names[i]);
    if (n==32209 || n==108106) {
        // Reuse one captured graph with different inputs. The reference plan
        // has separate storage and always uses the original implementation.
        Graph graph;
        Buffer<float> peak(1),reference(1);
        for (unsigned seed : {17u,39u}) {
            auto initialize=[&] {
                fill<<<4096,256,0,s>>>(ws.wide.data(),gamma.data(),freq.data(),pos.data(),n,seed);
                check_cuda(cudaGetLastError(),"fill input");
            };
            initialize();
            ws.prepare_qk(n,gamma.data(),gamma.data()+K,in,true,true);
            ref.run(ws.wide.data(),expected.data(),s,false);
            if (test.use_tma) {
                check_cuda(cudaMemsetAsync(reference.data(),0,4,s),"clear reference");
                reference_peak<<<4096,256,0,s>>>(expected.data(),n*A,reference.data());
                check_cuda(cudaMemsetAsync(peak.data(),0x7f,4,s),"poison peak");
            }
            initialize();
            graph.run(s,[&] {
                if (!ws.prepare_qk(n,gamma.data(),gamma.data()+K,in,true,false))
                    throw std::runtime_error("graph preparation");
                test.run(ws.wide.data(),ws.temp.data(),s,true,test.use_tma ? peak.data() : nullptr);
            });
            slot=0;
            same(expected,ws.temp);
            if (test.use_tma) same(reference,peak);
            check_cuda(cudaMemcpyAsync(flags,errors.data(),sizeof(int),cudaMemcpyDeviceToHost,s),"graph flags");
            s.sync();
            if (test.use_tma && flags[1]) throw std::runtime_error("graph peak mismatch");
            if (flags[0]) throw std::runtime_error("graph output mismatch");
        }
        if (test.use_tma && n==32209 && compact) {
            for (int scenario:{100,20,41,0,-1,-2}) {
                bool dynamic=scenario<=0;
                bool boundary=scenario==-2;
                test.enable_sparse(boundary ? 32000 : 2017,dynamic ? 0 : scenario,
                                   scenario!=-1,dynamic ? .9f : 0.f,s);
                test.sparse_active=true;
                Graph routed;
                for (int pass=0;pass<2;++pass) {
                    // Transition from a constant distribution to nonuniform
                    // scores in one captured graph. With only two eligible
                    // tiles the local window overlaps both protected ends.
                    bool random=scenario==100 || (dynamic && pass);
                    bool exact=scenario==100 || (dynamic && (!pass || boundary));
                    auto input=[&] {
                        if (random) fill<<<4096,256,0,s>>>(ws.wide.data(),gamma.data(),freq.data(),pos.data(),n,pass);
                        else uniform_input<<<4096,256,0,s>>>(ws.wide.data(),n);
                    };
                    input();
                    ws.prepare_qk(n,gamma.data(),gamma.data()+K,in,true,true);
                    ref.run(ws.wide.data(),expected.data(),s,false);
                    input();
                    routed.run(s,[&]{
                        ws.prepare_qk(n,gamma.data(),gamma.data()+K,in,true,false);
                        test.run(ws.wide.data(),ws.temp.data(),s,true);
                    });
                    check_sparse<<<4096,256,0,s>>>(expected.data(),ws.temp.data(),n,errors.data(),exact,dynamic);
                    check_cuda(cudaMemcpyAsync(flags,errors.data(),sizeof(int),cudaMemcpyDeviceToHost,s),"sparse flags");
                    s.sync();
                    if(flags[0]) throw std::runtime_error("sparse graph / summary mass mismatch");
                    double kept=test.retained_percent(pass+1,s);
                    if(exact && kept!=100.) throw std::runtime_error("expected all tiles");
                    if(dynamic && !exact && !(kept>50 && kept<100))
                        throw std::runtime_error("dynamic selection did not change on replay");
                }
            }
        }
        std::cout<<"tma="<<test.use_tma<<" graph_replays=2\n";
    }
    std::cout<<"rows="<<n<<" reused_bytes="<<ref.owned.bytes()-test.owned.bytes()<<'\n';
}
}

int main() try {
    Stream s;
    verify_controls(s);
    for (int n:{127,128,129,4097,32209,98304,108106}) verify(s,n,true);
    verify_projection(s,3*A);
    verify_projection(s,2*F);
    verify_int8_qkv(s);
    verify_turbo(s);
    verify_fused_int8(s,3*A);
    verify_fused_int8(s,2*F);
    verify_video_projection(s);
    for (int n : {1,7,8,9,15,16,17,31,32,33,63,64,65,127,128,129,383,4095,4096,4097,32209}) verify(s,n);
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
