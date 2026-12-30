#include "normal_matrix.cuh"
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_run_length_encode.cuh>
#include <climits>
#include <stdexcept>

namespace arborflow::three::sharp {
namespace {
using Key=unsigned long long;

template<class T>
__global__ void pathCounts(Coupling<T> op,Key* count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=op.space.domain.count)return;
    Key degree=op.start[i+1]-op.start[i];
    count[i]=degree*degree;
}

// For each velocity block row m form paths from pressure i to j. Radix
// sorting (i,j) retains the order of duplicate paths across subfaces.
template<class T>
__global__ void connect(Coupling<T> op,const Key* first,Key* key,int2* path) {
    int m=blockIdx.x,n=op.start[m+1]-op.start[m];
    for(int t=threadIdx.x;t<n*n;t+=blockDim.x) {
        int i=op.start[m]+t/n,j=op.start[m]+t%n;
        key[first[m]+t]=(Key(op.link[i].peer)<<32)|unsigned(op.link[j].peer);
        path[first[m]+t]={i,j};
    }
}

template<int N,bool weighted=false,class T>
__global__ void contract(Coupling<T> op,const Key* keys,const int* offsets,const int2* path,
                         int* rows,int* col,double* data,const Symmetric<T>* metric=nullptr) {
    int i=blockIdx.x,k=threadIdx.x;
    if(!weighted && !k) {
        atomicAdd(rows+(keys[i]>>32),1);
        col[i]=int(unsigned(keys[i]));
    }
    Symmetric<double> h{};
    if constexpr(weighted)h=primalMetric(*metric);
    double s=0.;
    for(int j=offsets[i];j<offsets[i+1];j++) {
        int x=path[j].x,y=path[j].y;
        auto a=k%N<np ? op.block[x].a[k%N]:op.square[x].a[k%N-np];
        auto v=k/N<np ? op.block[y].a[k/N]:op.square[y].a[k/N-np];
        for(int t=0;t<nodes;t++) {
            auto g=value(v[t]);
            if constexpr(weighted)g=applyMetric(h,g);
            s+=dot(value(a[t]),g);
        }
    }
    data[std::size_t(i)*N*N+k]=s;
}

__global__ void quadraticProduct(const int* offsets,const int* col,const double* values,
                                 const double* x,double* y) {
    int i=blockIdx.x,k=threadIdx.x;
    constexpr int n=extended;
    __shared__ double sum[n*n];
    double v=0.;
    for(int j=offsets[i];j<offsets[i+1];j++)
        v+=values[std::size_t(j)*n*n+k]*x[col[j]*n+k/n];
    sum[k]=v;
    __syncthreads();
    if(k<n) {
        for(int j=1;j<n;j++)v+=sum[j*n+k];
        y[i*n+k]=v;
    }
}

__global__ void product(const int* offsets,const int* col,const double* values,
                        const double* x,double* y) {
    int i=blockIdx.x,k=threadIdx.x;
    double v=0.;
    for(int j=offsets[i]+k/64;j<offsets[i+1];j+=threads/64)
        v+=values[std::size_t(j)*64+k%64]*x[col[j]*8+(k/8)%8];
    __shared__ double sum[threads];
    sum[k]=v;
    for(int n=threads/2;n>=8;n/=2) {
        __syncthreads();
        if(k<n)sum[k]+=sum[k+n];
    }
    if(k<8)y[i*8+k]=sum[k];
}

template<class T>
void prefix(gpu::DeviceArray<T>& a,gpu::DeviceArray<std::byte>& work) {
    size_t n=0;
    gpu::check(cub::DeviceScan::ExclusiveSum(nullptr,n,a.data(),a.data(),int(a.size())),"size matrix scan");
    work.resizeDiscard(n);
    gpu::check(cub::DeviceScan::ExclusiveSum(work.data(),n,a.data(),a.data(),int(a.size())),"matrix scan");
}
}

template<class T>
void NormalMatrix::build(Coupling<T> op,MatrixWork& scratch,bool keepPaths) {
    int n=op.space.domain.count;
    auto& work=scratch.scan;
    auto& first=scratch.first;
    first.resizeDiscard(n+1);
    first.fillBytes(0);
    pathCounts<<<blocks(n),threads>>>(op,first.data());
    prefix(first,work);
    Key total;
    gpu::check(cudaMemcpy(&total,first.data()+n,sizeof(total),cudaMemcpyDeviceToHost),"matrix path count");
    if(total>=INT_MAX)throw std::overflow_error("too many pressure paths");
    int length=int(total);
    auto& a=scratch.key;auto& b=scratch.sortedKey;
    auto& path=scratch.path;auto& sorted=scratch.sorted;
    a.resizeDiscard(length);b.resizeDiscard(length);
    path.resizeDiscard(length);sorted.resizeDiscard(length);
    connect<<<n,threads>>>(op,first.data(),a.data(),path.data());
    size_t bytes=0;
    gpu::check(cub::DeviceRadixSort::SortPairs(nullptr,bytes,a.data(),b.data(),path.data(),sorted.data(),
                                              length),"size pressure sort");
    work.resizeDiscard(bytes);
    gpu::check(cub::DeviceRadixSort::SortPairs(work.data(),bytes,a.data(),b.data(),path.data(),
                                              sorted.data(),length),"pressure sort");
    auto& offsets=scratch.offsets;auto& counts=scratch.counts;
    offsets.resizeDiscard(length+1);counts.resizeDiscard(1);
    offsets.fillBytes(0);
    gpu::check(cub::DeviceRunLengthEncode::Encode(nullptr,bytes,b.data(),a.data(),offsets.data(),
                                                 counts.data(),length),"size pressure compression");
    work.resizeDiscard(bytes);
    gpu::check(cub::DeviceRunLengthEncode::Encode(work.data(),bytes,b.data(),a.data(),offsets.data(),
                                                 counts.data(),length),"pressure compression");
    int rows=counts.download()[0];
    offsets.resizeDiscard(rows+1);
    prefix(offsets,work);
    columns_.resizeDiscard(rows);
    width_=op.width();
    entries_.resizeDiscard(std::size_t(rows)*width_*width_);
    offsets_.resizeDiscard(n+1);offsets_.fillBytes(0);
    if(op.square)
        contract<extended><<<rows,extended*extended>>>(op,a.data(),offsets.data(),sorted.data(),
                                                       offsets_.data(),columns_.data(),entries_.data());
    else contract<np><<<rows,64>>>(op,a.data(),offsets.data(),sorted.data(),offsets_.data(),columns_.data(),
                                   entries_.data());
    prefix(offsets_,work);
    if(keepPaths) {
        // These incidence products are independent of the affine pose.
        // Keep indices, not six more pressure matrices.
        pathStart_.swap(offsets);
        paths_.swap(sorted);
    }
    gpu::check(cudaGetLastError(),"assemble pressure cache");
}

template<class T>
void NormalMatrix::updateMetric(Coupling<T> op,const Symmetric<T>* metric) {
    int n=int(blockCount());
    if(!metric || !n || !paths_.size() || pathStart_.size()!=std::size_t(n+1))
        throw std::invalid_argument("missing pressure metric paths");
    if(op.square)
        contract<extended,true><<<n,extended*extended>>>(op,nullptr,pathStart_.data(),paths_.data(),
                                                        nullptr,nullptr,entries_.data(),metric);
    else contract<np,true><<<n,np*np>>>(op,nullptr,pathStart_.data(),paths_.data(),
                                        nullptr,nullptr,entries_.data(),metric);
    gpu::check(cudaGetLastError(),"update affine pressure metric");
}

void NormalMatrix::multiply(const double* p,double* out) const {
    if(width_==extended)
        quadraticProduct<<<int(offsets_.size())-1,extended*extended>>>(offsets_.data(),columns_.data(),
                                                                      entries_.data(),p,out);
    else product<<<int(offsets_.size())-1,threads>>>(offsets_.data(),columns_.data(),entries_.data(),p,out);
    gpu::check(cudaGetLastError(),"cached pressure product");
}

template void NormalMatrix::build(Coupling<double>,MatrixWork&,bool);
template void NormalMatrix::build(Coupling<Dual>,MatrixWork&,bool);
template void NormalMatrix::updateMetric(Coupling<double>,const Symmetric<double>*);
template void NormalMatrix::updateMetric(Coupling<Dual>,const Symmetric<Dual>*);
} // namespace arborflow::three::sharp
