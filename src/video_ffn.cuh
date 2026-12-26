#pragma once
#include "linear.cuh"
#include <climits>
#include <map>

namespace undercrank::detail {
// Shared by H3 video decoders. The two FFN variants differ in the order
// of the gate and value halves. All buffers belong to one decoder stream.
class VideoFFN {
    struct Packed {
        Buffer<std::byte> data;
        Buffer<float> scale{1};
    };
    std::map<std::string,Packed> weights;
    Buffer<BF> staging{2048*16384};
    Buffer<float> peak{1},scale{1};
    Buffer<std::byte> activation;
    int capacity;
    void quantize(const BF*,std::byte*,float*,int,int,bool,cudaStream_t);
    void project(Matmul&,const Packed&,const BF*,const BF*,BF*,int,int,int,bool);
    void gate(const BF*,BF*,int,bool,cudaStream_t);
public:
    explicit VideoFFN(int rows);
    // Output and wide need space for padded rows. Temporary and input do not.
    static int padded(int rows) {
        if (rows<1 || rows>INT_MAX/16384-15) throw std::length_error("video FFN row count");
        return (rows+15)/16*16;
    }
    template<class Load>
    void run(Matmul& mm,const std::string& up,const std::string& down,Load load,
             const BF* up_bias,const BF* down_bias,const BF* x,BF* wide,BF* temp,BF* y,
             int rows,bool gate_first) {
        if (rows<1 || rows>capacity) throw std::length_error("video FFN capacity");
        auto weight=[&](const std::string& key,int in,int out)->const Packed& {
            auto [it,fresh]=weights.try_emplace(key);
            auto& w=it->second;
            if (fresh) {
                w.data=Buffer<std::byte>(in*out);
                load(key,staging.data(),in,out);
                quantize(staging.data(),w.data.data(),w.scale.data(),in*out,in*out,false,mm.stream);
            }
            if (w.data.size()!=std::size_t(in)*out) throw std::logic_error("video FFN weight shape");
            return w;
        };
        // Load both weights before the gate produces the next activation peak.
        const auto& a=weight(up,2048,16384);
        const auto& b=weight(down,8192,2048);
        project(mm,a,up_bias,x,wide,rows,2048,16384,false);
        gate(wide,temp,rows,gate_first,mm.stream);
        project(mm,b,down_bias,temp,y,rows,8192,2048,true);
    }
};
} // namespace undercrank::detail
