#include "sdpa.cuh"
#ifdef UC_CUDNN
#include <cudnn.h>
#include <cmath>

namespace undercrank::detail {
namespace {
void check(cudnnStatus_t code,const char* name) {
    if (code!=CUDNN_STATUS_SUCCESS)
        throw std::runtime_error(std::string(name)+": "+cudnnGetErrorString(code));
}
struct Handle {
    cudnnHandle_t h{};
    explicit Handle(cudaStream_t s) {
        check(cudnnCreate(&h),"create cuDNN");
        auto status=cudnnSetStream(h,s);
        if (status!=CUDNN_STATUS_SUCCESS) cudnnDestroy(h);
        check(status,"set cuDNN stream");
    }
    ~Handle(){cudnnDestroy(h);}
};
struct Desc {
    cudnnBackendDescriptor_t p{};
    explicit Desc(cudnnBackendDescriptorType_t type) {
        check(cudnnBackendCreateDescriptor(type,&p),"create descriptor");
    }
    ~Desc(){cudnnBackendDestroyDescriptor(p);}
    Desc(const Desc&)=delete;
    void set(cudnnBackendAttributeName_t key,cudnnBackendAttributeType_t type,const void* value,int count=1) {
        check(cudnnBackendSetAttribute(p,key,type,count,value),"set descriptor");
    }
    void link(cudnnBackendAttributeName_t key,const Desc& d) {set(key,CUDNN_TYPE_BACKEND_DESCRIPTOR,&d.p);}
    void finish(const char* name) {check(cudnnBackendFinalize(p),name);}
};
struct Dimensions {
    int heads,depth;
};
struct Tensor:Desc {
    Tensor(Dimensions dims,int64_t id,int n,int64_t pitch,bool transpose=false):Desc(CUDNN_BACKEND_TENSOR_DESCRIPTOR) {
        bool scalar=!pitch;
        auto dtype=scalar ? CUDNN_DATA_FLOAT : CUDNN_DATA_BFLOAT16;
        int64_t shape[]={1,scalar?1:dims.heads,n,scalar?1:dims.depth};
        int64_t strides[]={scalar?1:n*pitch,scalar?1:dims.depth,scalar?1:pitch,1};
        if (transpose) {
            std::swap(shape[2],shape[3]);
            std::swap(strides[2],strides[3]);
        }
        int64_t alignment=scalar?4:16;
        set(CUDNN_ATTR_TENSOR_DIMENSIONS,CUDNN_TYPE_INT64,shape,4);
        set(CUDNN_ATTR_TENSOR_STRIDES,CUDNN_TYPE_INT64,strides,4);
        set(CUDNN_ATTR_TENSOR_UNIQUE_ID,CUDNN_TYPE_INT64,&id);
        set(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT,CUDNN_TYPE_INT64,&alignment);
        set(CUDNN_ATTR_TENSOR_DATA_TYPE,CUDNN_TYPE_DATA_TYPE,&dtype);
        if (scalar) set(CUDNN_ATTR_TENSOR_IS_BY_VALUE,CUDNN_TYPE_BOOLEAN,&scalar);
        finish("tensor");
    }
    Tensor(Dimensions dims,int64_t id,int n,int64_t width,cudnnDataType_t dtype,bool virt=true):Desc(CUDNN_BACKEND_TENSOR_DESCRIPTOR) {
        int64_t shape[]={1,dims.heads,n,width},strides[]={dims.heads*n*width,n*width,width,1};
        int64_t alignment=16;

        set(CUDNN_ATTR_TENSOR_DIMENSIONS,CUDNN_TYPE_INT64,shape,4);
        set(CUDNN_ATTR_TENSOR_STRIDES,CUDNN_TYPE_INT64,strides,4);
        set(CUDNN_ATTR_TENSOR_UNIQUE_ID,CUDNN_TYPE_INT64,&id);
        set(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT,CUDNN_TYPE_INT64,&alignment);
        set(CUDNN_ATTR_TENSOR_DATA_TYPE,CUDNN_TYPE_DATA_TYPE,&dtype);
        set(CUDNN_ATTR_TENSOR_IS_VIRTUAL,CUDNN_TYPE_BOOLEAN,&virt);
        finish("virtual tensor");
    }
};
constexpr auto fp=CUDNN_DATA_FLOAT;
struct Product:Desc {
    Desc config{CUDNN_BACKEND_MATMUL_DESCRIPTOR};
    Product(Desc& a,Desc& b,Desc& y):Desc(CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR) {
        config.set(CUDNN_ATTR_MATMUL_COMP_TYPE,CUDNN_TYPE_DATA_TYPE,&fp);
        config.finish("product config");
        link(CUDNN_ATTR_OPERATION_MATMUL_DESC,config);
        link(CUDNN_ATTR_OPERATION_MATMUL_ADESC,a);
        link(CUDNN_ATTR_OPERATION_MATMUL_BDESC,b);
        link(CUDNN_ATTR_OPERATION_MATMUL_CDESC,y);
        finish("product");
    }
};
struct Point:Desc {
    Desc config{CUDNN_BACKEND_POINTWISE_DESCRIPTOR};
    Point(cudnnPointwiseMode_t mode,Desc& x,Desc& y,Desc* b=nullptr):Desc(CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR) {
        config.set(CUDNN_ATTR_POINTWISE_MODE,CUDNN_TYPE_POINTWISE_MODE,&mode);
        config.set(CUDNN_ATTR_POINTWISE_MATH_PREC,CUDNN_TYPE_DATA_TYPE,&fp);
        config.finish("pointwise config");
        link(CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR,config);
        link(CUDNN_ATTR_OPERATION_POINTWISE_XDESC,x);
        if (b) link(CUDNN_ATTR_OPERATION_POINTWISE_BDESC,*b);
        link(CUDNN_ATTR_OPERATION_POINTWISE_YDESC,y);
        finish("pointwise");
    }
};
struct Reduce:Desc {
    Desc config{CUDNN_BACKEND_REDUCTION_DESCRIPTOR};
    Reduce(cudnnReduceTensorOp_t mode,Desc& x,Desc& y):Desc(CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR) {
        config.set(CUDNN_ATTR_REDUCTION_OPERATOR,CUDNN_TYPE_REDUCTION_OPERATOR_TYPE,&mode);
        config.set(CUDNN_ATTR_REDUCTION_COMP_TYPE,CUDNN_TYPE_DATA_TYPE,&fp);
        config.finish("reduce config");
        link(CUDNN_ATTR_OPERATION_REDUCTION_DESC,config);
        link(CUDNN_ATTR_OPERATION_REDUCTION_XDESC,x);
        link(CUDNN_ATTR_OPERATION_REDUCTION_YDESC,y);
        finish("reduce");
    }
};
}
struct DensePlan::Impl {
    Handle handle;
    Desc plan{CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR},pack{CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR};
    Buffer<std::byte> work;
    Buffer<float> lse;
    float scale;
    Impl(int n,BF* qkv,BF* output,cudaStream_t stream,Layout layout) : handle(stream) {
        const bool planar=layout==Layout::planar_video;
        const Dimensions dims=planar ? Dimensions{32,64} : Dimensions{H,K};
        const int width=dims.heads*dims.depth;
        const int pitch=planar ? width : 3*width;
        const std::size_t plane=planar ? std::size_t(n)*width : width;
        scale=1.f/std::sqrt(float(dims.depth));
        Tensor q(dims,1,n,pitch),k(dims,2,n,pitch,true),v(dims,3,n,pitch),
               o(dims,4,n,width),s(dims,5,1,0);
        Tensor dot(dims,6,n,n,fp),scaled(dims,7,n,n,fp),maximum(dims,8,n,1,fp),shift(dims,9,n,n,fp),
               weights(dims,10,n,n,fp),sum(dims,11,n,1,fp),prob(dims,12,n,n,CUDNN_DATA_BFLOAT16);
        Product qk(q,k,dot);
        Point mul(CUDNN_POINTWISE_MUL,dot,scaled,&s);
        Reduce max(CUDNN_REDUCE_TENSOR_MAX,scaled,maximum);
        Point sub(CUDNN_POINTWISE_SUB,scaled,shift,&maximum);
        Point exp(CUDNN_POINTWISE_EXP,shift,weights);
        Reduce add(CUDNN_REDUCE_TENSOR_ADD,weights,sum);
        Tensor logsum(dims,13,n,1,fp),stats(dims,14,n,1,fp,false);
        Point log(CUDNN_POINTWISE_LOG,sum,logsum);
        Point plus(CUDNN_POINTWISE_ADD,logsum,stats,&maximum);
        Point div(CUDNN_POINTWISE_DIV,weights,prob,&sum);
        Product pv(prob,v,o);
        cudnnBackendDescriptor_t ops[]={qk.p,mul.p,max.p,sub.p,exp.p,add.p,log.p,plus.p,div.p,pv.p};
        Desc graph(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
        graph.set(CUDNN_ATTR_OPERATIONGRAPH_HANDLE,CUDNN_TYPE_HANDLE,&handle.h);
        graph.set(CUDNN_ATTR_OPERATIONGRAPH_OPS,CUDNN_TYPE_BACKEND_DESCRIPTOR,ops,10);
        graph.finish("SDPA graph");
        Desc heur(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR);
        auto mode=CUDNN_HEUR_MODE_A;
        heur.link(CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH,graph);
        heur.set(CUDNN_ATTR_ENGINEHEUR_MODE,CUDNN_TYPE_HEUR_MODE,&mode);
        heur.finish("SDPA heuristic");
        Desc config(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
        int64_t count=0,bytes=0;
        check(cudnnBackendGetAttribute(heur.p,CUDNN_ATTR_ENGINEHEUR_RESULTS,CUDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,&count,&config.p),"SDPA engine");
        if (!count) throw std::runtime_error("no cuDNN SDPA engine for this shape");
        plan.set(CUDNN_ATTR_EXECUTION_PLAN_HANDLE,CUDNN_TYPE_HANDLE,&handle.h);
        plan.link(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,config);
        plan.finish("SDPA plan");
        check(cudnnBackendGetAttribute(plan.p,CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,CUDNN_TYPE_INT64,
                                       1,&count,&bytes),"SDPA workspace");
        if (bytes<0 || bytes>512ll*1024*1024) throw std::runtime_error("SDPA workspace exceeds limit");
        work=Buffer<std::byte>(bytes);
        void* ptr=work.data();
        lse=Buffer<float>(std::size_t(n)*dims.heads);
        void* data[]={qkv,qkv+plane,qkv+2*plane,output,&scale,lse.data()};
        int64_t ids[]={1,2,3,4,5,14};
        pack.set(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS,CUDNN_TYPE_VOID_PTR,data,6);
        pack.set(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS,CUDNN_TYPE_INT64,ids,6);
        pack.set(CUDNN_ATTR_VARIANT_PACK_WORKSPACE,CUDNN_TYPE_VOID_PTR,&ptr);
        pack.finish("SDPA arguments");
    }
};
DensePlan::DensePlan(int n,BF* qkv,BF* output,cudaStream_t s,Layout layout):impl_(std::make_unique<Impl>(n,qkv,output,s,layout)) {}
DensePlan::~DensePlan()=default;
void DensePlan::run() {check(cudnnBackendExecute(impl_->handle.h,impl_->plan.p,impl_->pack.p),"execute SDPA");}
}
#else
namespace undercrank::detail {
struct DensePlan::Impl {};
DensePlan::DensePlan(int,BF*,BF*,cudaStream_t,Layout){throw std::runtime_error("build with UC_CUDNN=ON for cuDNN SDPA");}
DensePlan::~DensePlan()=default;
void DensePlan::run(){throw std::logic_error("cuDNN unavailable");}
}
#endif
