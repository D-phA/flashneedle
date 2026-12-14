// fp32 inference layernorm: centered row stats + affine output fused (no upstream code copied).
// included after WarpReduce/StridedIndex/CheckCuda inside needle::cuda.
__global__ void LayerNormInferenceKernel(const float* input,const float* weight,
    const float* bias,float* output,size_t rows,int dim,CudaVec shape,CudaVec strides,
    size_t offset,size_t wo,size_t bo,size_t ws,size_t bs,float eps) {
  const int lane=threadIdx.x%32,warp=threadIdx.x/32;
  for(size_t row=size_t(blockIdx.x)*4+warp;row<rows;row+=size_t(gridDim.x)*4) {
    const size_t base=StridedIndex(row*size_t(dim),shape,strides,offset);
    const size_t step=strides.data[shape.size-1];
    float sum=0;
    for(int c=lane;c<dim;c+=32) sum+=input[base+size_t(c)*step];
    sum=WarpReduce<false>(sum);
    const float mean=__shfl_sync(0xffffffff,sum,0)/float(dim);
    float variance=0;
    for(int c=lane;c<dim;c+=32) {
      const float centered=input[base+size_t(c)*step]-mean;
      // separately rounded square then add, matches the baseline
      variance=__fadd_rn(variance,__fmul_rn(centered,centered));
    }
    variance=WarpReduce<false>(variance);
    const float denominator=sqrtf(__shfl_sync(0xffffffff,variance,0)/float(dim)+eps);
    for(int c=lane;c<dim;c+=32) {
      const float centered=input[base+size_t(c)*step]-mean;
      // _rn intrinsics block fma contraction, keeps the baseline's rounding
      const float normalized=__fdiv_rn(centered,denominator);
      output[row*size_t(dim)+c]=__fadd_rn(__fmul_rn(normalized,weight[wo+size_t(c)*ws]),bias[bo+size_t(c)*bs]);
    }
  }
}

inline void ValidateLayerNormView(const CudaArray& x,const std::vector<int32_t>& shape,
    const std::vector<int32_t>& strides,size_t offset) {
  if(shape.empty() || shape.size()>MAX_VEC_SIZE || shape.size()!=strides.size() || offset>=x.size)
    throw std::invalid_argument("invalid LayerNorm view");
  size_t remaining=x.size-offset-1;
  for(size_t i=0;i<shape.size();++i) {
    if(shape[i]<=0 || strides[i]<0) throw std::invalid_argument("invalid LayerNorm shape/stride");
    const size_t extent=MatmulCheckedProduct(size_t(shape[i]-1),size_t(strides[i]));
    if(extent>remaining) throw std::invalid_argument("LayerNorm view exceeds allocation");
    remaining-=extent;
  }
}

void LaunchLayerNormRow(const float* input,const float* weight,const float* bias,float* output,
    size_t rows,int dim,const CudaVec& shape,const CudaVec& strides,size_t offset,
    size_t wo,size_t bo,size_t ws,size_t bs,float eps);

// Row=false: warp per row; Row=true: one CTA per row (below)
template <bool Row>
void LayerNormInferenceT(const CudaArray& x,const CudaArray& weight,const CudaArray& bias,
    CudaArray* out,std::vector<int32_t> shape,std::vector<int32_t> strides,size_t offset,
    size_t wo,size_t bo,size_t ws,size_t bs,float eps) {
  if(shape.empty() || shape.size()>MAX_VEC_SIZE || shape.size()!=strides.size()
      || shape.back()<1 || shape.back()>8192 || !std::isfinite(eps) || eps<=0)
    throw std::invalid_argument("fused LayerNorm requires D=1..8192 and positive finite epsilon");
  size_t elements=1;
  for(size_t i=0;i<shape.size();++i) {
    if(shape[i]<0 || strides[i]<0) throw std::invalid_argument("invalid LayerNorm shape/stride");
    elements=MatmulCheckedProduct(elements,size_t(shape[i]));
  }
  if(out->size!=elements) throw std::invalid_argument("LayerNorm output size mismatch");
  if(!elements) return;
  ValidateLayerNormView(x,shape,strides,offset);
  const size_t dim=shape.back(),rows=elements/dim;
  if(wo>=weight.size || bo>=bias.size ||
     MatmulCheckedProduct(dim-1,ws)>weight.size-wo-1 || MatmulCheckedProduct(dim-1,bs)>bias.size-bo-1)
    throw std::invalid_argument("LayerNorm affine view exceeds allocation");
  if(out->ptr==x.ptr || out->ptr==weight.ptr || out->ptr==bias.ptr)
    throw std::invalid_argument("LayerNorm output must not alias inputs");
  if constexpr (Row) {
    LaunchLayerNormRow(x.ptr,weight.ptr,bias.ptr,out->ptr,rows,int(dim),VecToCuda(shape),VecToCuda(strides),
        offset,wo,bo,ws,bs,eps);
  } else {
    LayerNormInferenceKernel<<<unsigned(std::min(size_t(65535),(rows+3)/4)),128, 0, NeedleStream()>>>(
        x.ptr,weight.ptr,bias.ptr,out->ptr,rows,int(dim),VecToCuda(shape),VecToCuda(strides),offset,wo,bo,ws,bs,eps);
  }
  CheckCuda(cudaGetLastError());
}

// shared-stats fusion: cached self-attention normalizes the same input 3x,
// so compute the centered stats once and apply all three affine transforms
struct SharedNormParams {
  const float* weights[3];const float* biases[3];float* outputs[3];
  size_t offsets[6],steps[6];
};

__global__ void LayerNormSharedKernel(const float* input,SharedNormParams p,
    size_t rows,int dim,CudaVec shape,CudaVec strides,size_t offset,float eps) {
  const int lane=threadIdx.x%32,warp=threadIdx.x/32;
  for(size_t row=size_t(blockIdx.x)*4+warp;row<rows;row+=size_t(gridDim.x)*4) {
    const size_t base=StridedIndex(row*size_t(dim),shape,strides,offset),step=strides.data[shape.size-1];
    float sum=0;
    for(int c=lane;c<dim;c+=32) sum+=input[base+size_t(c)*step];
    sum=WarpReduce<false>(sum);
    const float mean=__shfl_sync(0xffffffff,sum,0)/float(dim);
    float variance=0;
    for(int c=lane;c<dim;c+=32) {
      const float centered=input[base+size_t(c)*step]-mean;
      variance=__fadd_rn(variance,__fmul_rn(centered,centered));
    }
    variance=WarpReduce<false>(variance);
    const float denominator=sqrtf(__shfl_sync(0xffffffff,variance,0)/float(dim)+eps);
    for(int c=lane;c<dim;c+=32) {
      const float normalized=__fdiv_rn(input[base+size_t(c)*step]-mean,denominator);
      #pragma unroll
      for(int i=0;i<3;++i) p.outputs[i][row*size_t(dim)+c]=__fadd_rn(
          __fmul_rn(normalized,p.weights[i][p.offsets[2*i]+size_t(c)*p.steps[2*i]]),
          p.biases[i][p.offsets[2*i+1]+size_t(c)*p.steps[2*i+1]]);
    }
  }
}

void LaunchLayerNormSharedRow(const float* input,const SharedNormParams& p,size_t rows,int dim,
    const CudaVec& shape,const CudaVec& strides,size_t offset,float eps);

template <bool Row>
void LayerNormSharedT(const CudaArray& x,const CudaArray& wq,const CudaArray& bq,
    const CudaArray& wk,const CudaArray& bk,const CudaArray& wv,const CudaArray& bv,
    CudaArray* oq,CudaArray* ok,CudaArray* ov,std::vector<int32_t> shape,
    std::vector<int32_t> strides,size_t offset,std::vector<size_t> offsets,
    std::vector<size_t> steps,float eps) {
  if(shape.empty() || shape.size()>MAX_VEC_SIZE || shape.size()!=strides.size() ||
      shape.back()<1 || shape.back()>8192 || offsets.size()!=6 || steps.size()!=6 ||
      !std::isfinite(eps) || eps<=0) throw std::invalid_argument("invalid shared LayerNorm descriptor");
  size_t elements=1;
  for(size_t i=0;i<shape.size();++i) {
    if(shape[i]<0 || strides[i]<0) throw std::invalid_argument("invalid shared LayerNorm shape/stride");
    elements=MatmulCheckedProduct(elements,size_t(shape[i]));
  }
  CudaArray* outputs[]={oq,ok,ov};const CudaArray* affines[]={&wq,&bq,&wk,&bk,&wv,&bv};
  for(auto out:outputs) {
    if(out->size!=elements) throw std::invalid_argument("shared LayerNorm output size mismatch");
    if(out->ptr==x.ptr) throw std::invalid_argument("shared LayerNorm output alias");
    for(auto affine:affines) if(out->ptr==affine->ptr) throw std::invalid_argument("shared LayerNorm affine alias");
  }
  if(oq->ptr==ok->ptr || oq->ptr==ov->ptr || ok->ptr==ov->ptr)
    throw std::invalid_argument("shared LayerNorm outputs alias");
  if(!elements) return;
  ValidateLayerNormView(x,shape,strides,offset);
  SharedNormParams p{};const size_t dim=shape.back(),rows=elements/dim;
  for(int i=0;i<6;++i) {
    if(offsets[i]>=affines[i]->size || MatmulCheckedProduct(dim-1,steps[i])>affines[i]->size-offsets[i]-1)
      throw std::invalid_argument("shared LayerNorm affine view exceeds allocation");
    p.offsets[i]=offsets[i];p.steps[i]=steps[i];
  }
  for(int i=0;i<3;++i) {p.weights[i]=affines[2*i]->ptr;p.biases[i]=affines[2*i+1]->ptr;p.outputs[i]=outputs[i]->ptr;}
  if constexpr (Row) {
    LaunchLayerNormSharedRow(x.ptr,p,rows,int(dim),VecToCuda(shape),VecToCuda(strides),offset,eps);
  } else {
    LayerNormSharedKernel<<<unsigned(std::min(size_t(65535),(rows+3)/4)),128, 0, NeedleStream()>>>(
        x.ptr,p,rows,int(dim),VecToCuda(shape),VecToCuda(strides),offset,eps);
  }
  CheckCuda(cudaGetLastError());
}

// few-row layernorm (NEEDLE_LAYER_NORM_KERNEL=row, default). at 1-8 rows a lone warp walks
// the row in dim/32 dependent steps, 3 times. here one CTA owns a row and each thread keeps
// its columns in registers: one read, every load in flight. block reductions are fixed-order
// trees (deterministic); elementwise rounding matches the kernels above, only sum order differs.
struct LayerNormRowPlan { int threads, vpt; };

// ~4 columns per thread, threads a multiple of 32, max 1024; vpt in {1,2,4,8}
inline LayerNormRowPlan LayerNormRowPlanFor(int dim) {
  const int threads=std::min(1024,std::max(32,((dim+3)/4+31)/32*32));
  const int needed=(dim+threads-1)/threads;
  return {threads,needed<=1?1:needed<=2?2:needed<=4?4:8};
}

__device__ __forceinline__ float LayerNormBlockSum(float value,float* scratch) {
  const int lane=threadIdx.x%32,warp=threadIdx.x/32,warps=blockDim.x/32;
  value=WarpReduce<false>(value);
  if(lane==0) scratch[warp]=value;
  __syncthreads();
  if(warp==0) {
    const float total=WarpReduce<false>(lane<warps?scratch[lane]:0.0f);
    if(lane==0) scratch[32]=total;
  }
  __syncthreads();
  const float result=scratch[32];
  __syncthreads();  // every thread has read the total before the scratch is reused
  return result;
}

// load one row into registers (column threadIdx.x + i*blockDim.x), return its mean and
// denominator. padding columns are zero and excluded from the variance
template <int VPT>
__device__ __forceinline__ float2 LayerNormRowStats(const float* input,size_t base,size_t step,
    int dim,float eps,float (&v)[VPT],float* scratch) {
  #pragma unroll
  for(int i=0;i<VPT;++i) {
    const int c=threadIdx.x+i*blockDim.x;
    v[i]=c<dim?input[base+size_t(c)*step]:0.0f;
  }
  float sum=0;
  #pragma unroll
  for(int i=0;i<VPT;++i) sum+=v[i];
  const float mean=LayerNormBlockSum(sum,scratch)/float(dim);
  float variance=0;
  #pragma unroll
  for(int i=0;i<VPT;++i) {
    if(int(threadIdx.x+i*blockDim.x)<dim) {
      const float centered=v[i]-mean;
      variance=__fadd_rn(variance,__fmul_rn(centered,centered));
    }
  }
  return make_float2(mean,sqrtf(LayerNormBlockSum(variance,scratch)/float(dim)+eps));
}

template <int VPT>
__global__ void __launch_bounds__(1024) LayerNormRowKernel(const float* input,const float* weight,
    const float* bias,float* output,size_t rows,int dim,CudaVec shape,CudaVec strides,
    size_t offset,size_t wo,size_t bo,size_t ws,size_t bs,float eps) {
  __shared__ float scratch[33];
  const size_t step=strides.data[shape.size-1];
  for(size_t row=blockIdx.x;row<rows;row+=gridDim.x) {
    float v[VPT];
    const float2 stats=LayerNormRowStats<VPT>(input,StridedIndex(row*size_t(dim),shape,strides,offset),
        step,dim,eps,v,scratch);
    #pragma unroll
    for(int i=0;i<VPT;++i) {
      const int c=threadIdx.x+i*blockDim.x;
      if(c<dim) {
        const float normalized=__fdiv_rn(v[i]-stats.x,stats.y);
        output[row*size_t(dim)+c]=__fadd_rn(__fmul_rn(normalized,weight[wo+size_t(c)*ws]),bias[bo+size_t(c)*bs]);
      }
    }
  }
}

template <int VPT>
__global__ void __launch_bounds__(1024) LayerNormSharedRowKernel(const float* input,SharedNormParams p,
    size_t rows,int dim,CudaVec shape,CudaVec strides,size_t offset,float eps) {
  __shared__ float scratch[33];
  const size_t step=strides.data[shape.size-1];
  for(size_t row=blockIdx.x;row<rows;row+=gridDim.x) {
    float v[VPT];
    const float2 stats=LayerNormRowStats<VPT>(input,StridedIndex(row*size_t(dim),shape,strides,offset),
        step,dim,eps,v,scratch);
    #pragma unroll
    for(int i=0;i<VPT;++i) {
      const int c=threadIdx.x+i*blockDim.x;
      if(c<dim) {
        const float normalized=__fdiv_rn(v[i]-stats.x,stats.y);
        #pragma unroll
        for(int j=0;j<3;++j) p.outputs[j][row*size_t(dim)+c]=__fadd_rn(
            __fmul_rn(normalized,p.weights[j][p.offsets[2*j]+size_t(c)*p.steps[2*j]]),
            p.biases[j][p.offsets[2*j+1]+size_t(c)*p.steps[2*j+1]]);
      }
    }
  }
}

inline unsigned LayerNormRowGrid(size_t rows) { return unsigned(std::min(rows,size_t(2147483647))); }

void LaunchLayerNormRow(const float* input,const float* weight,const float* bias,float* output,
    size_t rows,int dim,const CudaVec& shape,const CudaVec& strides,size_t offset,
    size_t wo,size_t bo,size_t ws,size_t bs,float eps) {
  const LayerNormRowPlan plan=LayerNormRowPlanFor(dim);
  const unsigned grid=LayerNormRowGrid(rows);
  switch(plan.vpt) {
    case 1: LayerNormRowKernel<1><<<grid,plan.threads, 0, NeedleStream()>>>(input,weight,bias,output,rows,dim,shape,strides,offset,wo,bo,ws,bs,eps); break;
    case 2: LayerNormRowKernel<2><<<grid,plan.threads, 0, NeedleStream()>>>(input,weight,bias,output,rows,dim,shape,strides,offset,wo,bo,ws,bs,eps); break;
    case 4: LayerNormRowKernel<4><<<grid,plan.threads, 0, NeedleStream()>>>(input,weight,bias,output,rows,dim,shape,strides,offset,wo,bo,ws,bs,eps); break;
    default: LayerNormRowKernel<8><<<grid,plan.threads, 0, NeedleStream()>>>(input,weight,bias,output,rows,dim,shape,strides,offset,wo,bo,ws,bs,eps); break;
  }
}

void LaunchLayerNormSharedRow(const float* input,const SharedNormParams& p,size_t rows,int dim,
    const CudaVec& shape,const CudaVec& strides,size_t offset,float eps) {
  const LayerNormRowPlan plan=LayerNormRowPlanFor(dim);
  const unsigned grid=LayerNormRowGrid(rows);
  switch(plan.vpt) {
    case 1: LayerNormSharedRowKernel<1><<<grid,plan.threads, 0, NeedleStream()>>>(input,p,rows,dim,shape,strides,offset,eps); break;
    case 2: LayerNormSharedRowKernel<2><<<grid,plan.threads, 0, NeedleStream()>>>(input,p,rows,dim,shape,strides,offset,eps); break;
    case 4: LayerNormSharedRowKernel<4><<<grid,plan.threads, 0, NeedleStream()>>>(input,p,rows,dim,shape,strides,offset,eps); break;
    default: LayerNormSharedRowKernel<8><<<grid,plan.threads, 0, NeedleStream()>>>(input,p,rows,dim,shape,strides,offset,eps); break;
  }
}
