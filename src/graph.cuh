#pragma once
#include <undercrank/gpu.hpp>

namespace undercrank::detail {
// A graph owns no tensor storage. Its caller holds the stream, fixed-shape
// buffers and weights for the complete lifetime of this execution plan.
class Graph {
    cudaGraphExec_t exec_{};
public:
    Graph()=default;
    Graph(const Graph&)=delete;
    Graph& operator=(const Graph&)=delete;
    ~Graph(){ if (exec_) cudaGraphExecDestroy(exec_); }
    template<class F> void run(cudaStream_t s,F body) {
        if (!exec_) {
            cudaGraph_t graph{};
            check_cuda(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal),"begin denoiser capture");
            try {body();}
            catch (...) {
                cudaStreamEndCapture(s,&graph);
                if (graph) cudaGraphDestroy(graph);
                throw;
            }
            check_cuda(cudaStreamEndCapture(s,&graph),"end denoiser capture");
            auto status=cudaGraphInstantiate(&exec_,graph,0);
            cudaGraphDestroy(graph);
            check_cuda(status,"instantiate denoiser graph");
        }
        check_cuda(cudaGraphLaunch(exec_,s),"replay denoiser graph");
    }
};
} // namespace undercrank::detail
