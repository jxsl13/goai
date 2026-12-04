"""Private native experiment on dispatched Linux hosts."""
import csv
import json
import os
from pathlib import Path
import random
import statistics
import subprocess as sp
import tempfile
import numpy as np
import bench_grouped_decode as bench

w = Path.cwd()
go_path = w / "backend/blas/prefill.go"
c_path = w / "backend/blas/prefill.c"
go = go_path.read_text()
native = c_path.read_text()
shapes_path = w / "testdata/cpu_prompt_attention_shapes.csv"
cases = bench.shapes(shapes_path)
oracle = {c["case"]: bench.numpy_op(*(x.astype(np.float64) for x in bench.inputs(c)), causal=bool(int(c["causal"])))().transpose(2, 0, 1, 3).ravel() for c in cases}
poly = """
  for (int i = 0; i < n; ++i) if(row[i]>peak) peak=row[i];
  for (int i=0;i<n;++i) {
    float x=row[i]-peak;
    x = x>=-87.33654f && x<=0 ? x : -87.33654f;
    int k=(int)(x*1.44269504088896341f-0.5f);
    float r=x-k*0.693359375f;
    r-=k*-2.1219444e-4f;
    float p=1.9875691500e-4f;
    p=p*r+1.3981999507e-3f;
    p=p*r+8.3334519073e-3f;
    p=p*r+4.1665795894e-2f;
    p=p*r+1.6666665459e-1f;
    p=p*r+0.5f;
    uint32_t expbits=(uint32_t)(k+127)<<23;
    float exp2;memcpy(&exp2,&expbits,sizeof(exp2));
    row[i]=(p*r*r+r+1)*exp2;
  }
  float sums[4]={0};int j=0;
  for (;j+4<=n;j+=4)for(int lane=0;lane<4;++lane)sums[lane]+=row[j+lane];
  sum=(sums[0]+sums[1])+(sums[2]+sums[3]);for(;j<n;++j)sum+=row[j];
"""
lo=native.index('  for (int i = 0; i < n; ++i) peak = fmaxf(peak, row[i]);')
hi=native.index('#endif',lo)
pc=native[:lo]+poly+native[hi:]
def packed(c,mg,all_views):
  s=mg.replace('size := band * (keys + 1)','size := band*(keys+1)+2*(keys+band)*dim')
  c=c.replace('  for (int job = first;', '''  float *pk=inverse+band,*pv=pk+(size_t)keys*dim,*pq=pv+(size_t)keys*dim,*po=pq+(size_t)band*dim;
  int last_batch=-1,last_kv=-1;
  for (int job = first;''')
  c=c.replace('    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, visible, dim,','''    if(batch!=last_batch || kv_feature!=last_kv){
      for(int i=0;i<keys;++i){
        memcpy(pk+(size_t)i*dim,k+(krow+i)*ks+kv_feature,(size_t)dim*4);
        memcpy(pv+(size_t)i*dim,v+(krow+i)*vs+kv_feature,(size_t)dim*4);
      }
      last_batch=batch;last_kv=kv_feature;
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, visible, dim,''')
  c=c.replace('k + krow * ks + kv_feature,\n                ks,','pk,\n                dim,').replace('v + krow * vs + kv_feature, vs','pv, dim')
  if all_views:
    c=c.replace('    if(batch!=last_batch', '    for(int i=0;i<rows;++i)memcpy(pq+(size_t)i*dim,q+(qrow+i)*qs+feature,(size_t)dim*4);\n    if(batch!=last_batch')
    c=c.replace('q + qrow * qs + feature, qs,','pq, dim,').replace('pv, dim, 0, output, width','pv, dim, 0, po, dim').replace('row[j] *= inverse[i]','row[j] = po[(size_t)i*dim+j]*inverse[i]')
  return s,c
# The fast-math attribute is confined to the exponent sweep after finite inputs.
vc=native.replace('static float softmax_sum','__attribute__((optimize("O3","fast-math"))) static float softmax_sum')
modes={'reference':(go,native),'poly':(go,pc),'vec-libm':(go,vc),'pack-kv':packed(native,go,False),'packed-poly':packed(pc,go,True),'pack-all':packed(native,go,True),'poly-32':(go.replace('min(128, queries,','min(32, queries,'),pc),'poly-64':(go.replace('min(128, queries,','min(64, queries,'),pc)}
e={**os.environ,'CGO_ENABLED':'1','GOEXPERIMENT':'simd'}
dest=Path('probe-results');dest.mkdir()
with tempfile.TemporaryDirectory() as td,(dest/'samples.csv').open('w',newline='') as f:
 p=Path(td)
 for name,(gg,cc) in modes.items():
  gs=p/(name+'.go');cs=p/(name+'.c');gs.write_text(gg);cs.write_text(cc)
  overlay=p/(name+'.json');overlay.write_text(json.dumps({'Replace':{str(go_path):str(gs),str(c_path):str(cs)}}))
  sp.run(['go','test','-c','-tags','blas','-overlay',overlay,'-o',p/(name+'.test'),'./backend/cpu'],env=e,check=True)
 wr=csv.writer(f,lineterminator='\n');wr.writerow(('workers','round','engine','case','sample','ns','bytes','allocs','max_abs'))
 rng=random.Random(44)
 for workers in [1,int(sp.check_output(['nproc']))]:
  for rd in range(1,5):
   order=['ordinary',*modes];rng.shuffle(order)
   for name in order:
    sub=p/name;sub.mkdir(exist_ok=True)
    env={**e,'GOMAXPROCS':str(workers),'OPENBLAS_NUM_THREADS':'1','GOAI_GROUPED_DECODE_BACKEND':'cpu' if name=='ordinary' else 'blas','GOAI_GROUPED_DECODE_SHAPES':str(shapes_path)}
    obs=bench.go_timings(p/(('reference' if name=='ordinary' else name)+'.test'),workers,env,sub)
    diffs={}
    for c,ref in oracle.items():
     v=np.fromfile(sub/(c+'.f32'),'<f4');assert v.shape==ref.shape and np.isfinite(v).all()
     diffs[c]=float(np.max(np.abs(v-ref)));assert diffs[c]<2e-5,(c,name,diffs[c])
    for c,j,ns,mem,alloc in obs:wr.writerow([workers,rd,name,c,j,ns,mem,alloc,diffs[c]])
    f.flush()
   print(workers,rd,'passed',flush=True)
