#include "../src/linear.cuh"
#include <bit>
#include <iostream>
#include <vector>

using namespace undercrank;
using namespace undercrank::detail;

template<class T> Buffer<T> upload(const std::vector<T>& values) {
    Buffer<T> out(values.size());
    check_cuda(cudaMemcpy(out.data(),values.data(),out.bytes(),cudaMemcpyHostToDevice),"upload");
    return out;
}

void check_projection(int rows,int capacity) {
    Stream s;
    Matmul mm(s);
    // Include padding, a zero row, a partial second tile, and both rotation groups.
    constexpr int cols=512, out=32;
    mm.reserve(rows,capacity,out,0);
    std::vector<BF> x(rows*cols,BF(0.f)), result(rows*out);
    std::vector<std::int8_t> w(out*cols);
    std::vector<float> scale(out);
    for (int i=1;i<rows;++i) x[i*cols+i%cols]=BF(i%2 ? 16.f : -32.f);
    for (int j=0;j<out;++j) {
        scale[j]=float(1+j%4)/16.f;
        for (int k=0;k<cols;++k) w[j*cols+k]=(j*19+k*31+k/7)%21-10;
    }
    auto input=upload(x);
    auto weight=upload(w);
    Buffer<BF> output(rows*out);
    for (auto kind : {Quant::int8_row, Quant::int8_tensor, Quant::int8_convrot}) {
        bool scalar=kind==Quant::int8_tensor;
        auto scales=upload(scalar ? std::vector<float>{scale[0]} : scale);
        project(mm,{weight.data(),scales.data(),out,cols,kind},input.data(),output.data(),rows);
        check_cuda(cudaMemcpyAsync(result.data(),output.data(),output.bytes(),cudaMemcpyDeviceToHost,s),"read");
        s.sync();
        for (int i=0;i<rows;++i) for (int j=0;j<out;++j) {
            int k=i%cols;
            float expected=float(w[j*cols+k]);
            if (kind==Quant::int8_convrot) {
                expected=0.f;
                for (int t=k/256*256;t<k/256*256+256;++t) {
                    // Kronecker product of H4 with a negative counter-diagonal.
                    int sign=1;
                    for (int d=0;d<8;d+=2) if ((((k^t)>>d)&3)==3) sign=-sign;
                    expected+=float(sign*w[j*cols+t])/16.f;
                }
            }
            expected*=float(x[i*cols+k])*scale[scalar?0:j];
            if (float(result[i*out+j])!=float(BF(expected)))
                throw std::runtime_error("INT8 projection mismatch");
        }
    }
}

int main() try {
    check_projection(1025,512);
    // Additional input capacity lets the large tile share the activation buffer.
    check_projection(8193,1536);
    std::cout<<"INT8 per-row, tensor and ConvRot projection checks passed\n";
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
