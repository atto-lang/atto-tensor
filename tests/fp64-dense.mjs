import assert from 'node:assert/strict';
import {mkdtempSync, readFileSync, rmSync, writeFileSync, existsSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join,resolve} from 'node:path';
import {spawnSync} from 'node:child_process';

const compiler=resolve(process.argv[2]);
const target=process.argv[3]??'wasm';
assert.ok(['wasm','esm','llvm'].includes(target));
const ext={wasm:'wasm',esm:'mjs',llvm:'ll'}[target];
const dir=mkdtempSync(join(tmpdir(),'atto-training-'));
const kernel=readFileSync('src/fp64_dense.atto','utf8');
const model=readFileSync('examples/xor_sgd.atto','utf8');
let executed=0, rejected=0;
function run(source,expected){
  const file=join(dir,'case.atto'), out=join(dir,'case.'+ext);
  writeFileSync(file,source);
  rmSync(out,{force:true});
  const p=spawnSync(compiler,[file,'-o',out,...(target==='esm'?['--emit=js']:[])],{encoding:'utf8',timeout:20000});
  assert.ifError(p.error);
  assert.equal(p.signal,null);
  if(typeof expected==='string'){
    assert.notEqual(p.status,0);
    assert.ok(p.stderr.includes(expected),p.stderr);
    assert.ok(!existsSync(out));
    rejected++;
    return;
  }
  assert.equal(p.status,0,p.stderr);
  function invoke(cmd,args){
    const child=spawnSync(cmd,args,{encoding:'utf8',timeout:30000});
    assert.ifError(child.error);
    assert.equal(child.signal,null);
    assert.equal(child.status,0,child.stderr);
    return child.stdout;
  }
  if(target==='esm'){
    const runner=`
      import {pathToFileURL} from 'node:url';
      const {instantiate}=await import(pathToFileURL(process.argv[1]));
      const guest=instantiate().exports;
      console.log(String(guest.main()),guest.panic_code.value);
    `;
    assert.equal(invoke(process.execPath,['--input-type=module','-e',runner,out]),expected+' 0\n');
    executed++;
    return;
  }
  if(target==='llvm'){
    const ir=readFileSync(out,'utf8');
    assert.match(ir,/define i32 @atto_array_run\(/);
    assert.match(ir,/store double /);
    assert.doesNotMatch(ir,/\b(?:fast|contract|reassoc)\b/);
    const driver=join(dir,'check.c'),exe=join(dir,'case');
    writeFileSync(driver,`
      #include <stdint.h>
      #include <stdio.h>
      #include <inttypes.h>
      extern int32_t atto_array_run(int64_t, int64_t *);
      int main(void) {
        for (int i=0;i<2;i++) {
          int64_t value=-1;
          int32_t status=atto_array_run(1048576,&value);
          printf("%" PRId32 " %" PRId64 "\\n",status,value);
        }
        return 0;
      }
    `);
    for(const opt of ['-O0','-O2']){
      rmSync(exe,{force:true});
      invoke('clang',[opt,'-Wno-override-module','-ffp-contract=off',out,driver,'-o',exe]);
      assert.equal(invoke(exe,[]),('0 '+expected+'\n').repeat(2));
    }
    executed++;
    return;
  }
  const mod=new WebAssembly.Module(readFileSync(out));
  assert.deepEqual(WebAssembly.Module.imports(mod),[]);
  const guest=new WebAssembly.Instance(mod,{}).exports;
  assert.equal(guest.main(),BigInt(expected));
  if(guest.panic_code)assert.equal(guest.panic_code.value,0);
  executed++;
}

const range=n=>Array.from({length:n},(_,i)=>i);
const sum=xs=>xs.reduce((a,b)=>a+b,0);
function fp(x){
  assert.ok(Number.isFinite(x));
  if(Number.isInteger(x))return x+'.0';
  const [m,e]=String(Math.abs(x)).split('e-');
  return e===undefined?String(x):(x<0?'-':'')+'0.'+'0'.repeat(Number(e)-1)+m.replace('.','');
}
const array=xs=>'['+xs.map(fp).join(',')+']';
const samples=[[-1,-1,1],[-1,1,1],[1,-1,1],[1,1,1]];
const labels=[0,1,1,0];
const units=range(8);
function predict(w,x){
  const z=units.map(i=>x[0]*w[i]+x[1]*w[i+8]+w[i+16]);
  return {z,y:sum(z.map((v,i)=>(v*v)*w[i+24]))+w[32]};
}
const loss=w=>sum(samples.map((x,i)=>(predict(w,x).y-labels[i])**2))/4;
function training(seed){
  // Preserve the two seeds of the bounded profile, reordering [8,3] to [3,8].
  const init=range(33).map(()=>{
    seed=(Math.imul(1664525,seed)+1013904223)>>>0;
    return ((seed>>>28)-8)/16;
  });
  const initial=init.map((v,i)=>i<24?init[(i%8)*3+Math.floor(i/8)]:v);
  const w=initial.slice(), trace=[];
  for(let step=0;step<4;step++){
    const rows=samples.map((x,i)=>{
      const {z,y}=predict(w,x);
      const d=(y-labels[i])/2;
      return [...x.flatMap(v=>z.map((a,j)=>v*(d*w[24+j]*(2*a)))),
              ...z.map(a=>(a*a)*d),d];
    });
    const before=loss(w);
    const g=w.map((_,k)=>{
      const grad=sum(rows.map(row=>row[k]));
      const shift=t=>w.map((x,j)=>j===k?x+t:x);
      const h=2**-18;
      assert.ok(Math.abs(grad-(loss(shift(h))-loss(shift(-h)))/(2*h))<1e-8);
      return grad;
    });
    for(let k=0;k<33;k++) w[k]-=0.125*g[k];
    trace.push(...g,...w);
    assert.ok(loss(w)<before);
  }
  const final=samples.map(x=>predict(w,x).y);
  assert.deepEqual(final.map(v=>Number(v>=0.5)),labels);
  assert.ok(loss(w)<0.005);
  trace.push(...final);
  // No reference values are arguments of train_xor. Compare only after return.
  return kernel+'\n'+model+`
pub fnc main(): int {
  val Array<float> x = ${array(samples.flat())};
  val Array<float> targets = ${array(labels)};
  val Array<float> w = ${array(initial.slice(0,24))};
  val Array<float> v = ${array(initial.slice(24,32))};
  val Array<float> bias = ${array([initial[32]])};
  val history = zeros(268);
  if !train_xor(x, targets, borrow! w, borrow! v, borrow! bias, borrow! history) do return 5; fi
  val Array<float> expected = ${array(trace)};
  for (let int i = 0; i < 268; set i <- i + 1) {
    if history[i] neq expected[i] do return 7; fi
  }
  return 42;
}`;
}

function matrices(){
  let tested=0;
  for(const m of range(4))for(const k of range(4))for(const n of range(4)){
    const a=range(m*k).map(i=>i/2-1), b=range(k*n).map(i=>2-i/4);
    const product=range(m*n).map(i=>sum(range(k).map(p=>a[Math.floor(i/n)*k+p]*b[p*n+i%n])));
    const dc=range(m*n).map(i=>i+0.5);
    const da=a.map((_,i)=>sum(range(n).map(j=>dc[Math.floor(i/k)*n+j]*b[(i%k)*n+j])));
    const db=b.map((_,j)=>sum(range(m).map(i=>a[i*k+Math.floor(j/n)]*dc[i*n+j%n])));
    const check=(name,values)=>values.map((x,i)=>'if '+name+'['+i+'] neq '+fp(x)+' do return 9; fi').join('\n');
    run(kernel+`
pub fnc main(): int {
  val Array<float> a = ${array(a)};
  val Array<float> b = ${array(b)};
  val Array<float> c = ${array(product.map(()=>99))};
  val Array<float> dc = ${array(dc)};
  val Array<float> da = ${array(a.map(()=>99))};
  val Array<float> db = ${array(b.map(()=>99))};
  if !fp64_matmul_into(${m}, ${k}, ${n}, a, false, b, false, borrow! c) do return 5; fi
  if !fp64_matmul_vjp_into(${m}, ${k}, ${n}, a, b, dc, borrow! da, borrow! db) do return 6; fi
  ${check('c',product)}
  ${check('da',da)}
  ${check('db',db)}
  ${check('a',a)}
  ${check('b',b)}
  ${check('dc',dc)}
  return 42;
}`,42);
    tested++;
  }
  assert.equal(tested,64);
}

try{
  run(kernel+`
pub fnc main(): int {
  val Array<float> a = [2.5];
  val Array<float> b = [3.0];
  val Array<float> dest = [17.0];
  val Array<float> empty = [];
  if fp64_matrix_fits(1, 1, 1, 7) || !fp64_matrix_fits(1, 1, 1, 8) do return 1; fi
  if fp64_matrix_fits(0, 0, 0, -1) || !fp64_matrix_fits(0, 0, 0, 0) do return 2; fi
  if fp64_matrix_fits(268435456, 1, 268435456, 2147483647) do return 3; fi
  if fp64_matmul_into(9223372036854775807, 2, 0, a, false, b, false, borrow! dest) do return 4; fi
  if fp64_matmul_into(-1, 1, 1, a, false, b, false, borrow! dest) do return 5; fi
  if fp64_matmul_into(1, 1, 2, a, false, b, false, borrow! dest) do return 6; fi
  if fp64_matmul_vjp_into(1, 1, 1, a, b, a, borrow! dest, borrow! empty) do return 7; fi
  if dest[0] neq 17.0 do return 8; fi
  return 42;
}`,42);
  // Keep alloc.arena out of the borrowed-only product and pullback guests.
  const arena=readFileSync('src/fp64_arena.atto','utf8');
  run(arena+`
pub fnc main(): int {
  val Array<float> cells = [91.0, -1.0, -1.0, -1.0, -1.0, 92.0];
  if fp64_reserve_zeroed(borrow! cells, 1, 2, 2) neq 5 do return 1; fi
  for (let int i = 1; i < 5; set i <- i + 1) {
    if cells[i] neq 0.0 do return 2; fi
  }
  if cells[0] neq 91.0 || cells[5] neq 92.0 do return 3; fi
  if fp64_reserve_zeroed(borrow! cells, 5, 1, 2) neq -1 do return 4; fi
  if fp64_reserve_zeroed(borrow! cells, 6, 0, 1) neq 6 do return 5; fi
  if fp64_reserve_zeroed(borrow! cells, 0, 0, -1) neq -1 do return 6; fi
  if fp64_reserve_zeroed(borrow! cells, 0, 2147483647, 2147483647) neq -1 do return 7; fi
  if fp64_reserve_zeroed(borrow! cells, -1, 1, 1) neq -1 do return 8; fi
  if cells[0] neq 91.0 || cells[5] neq 92.0 do return 9; fi
  if fp64_reserve_zeroed(borrow! cells, 5, 1, 1) neq 6 || cells[5] neq 0.0 do return 10; fi
  return 42;
}`,42);
  run(kernel+`
pub fnc main(): int {
  val Array<float> a = [-1.0, 1.0, 2.0];
  val Array<float> b = [-2.0, 3.0, 4.0, 91.0, 5.0, 6.0, -3.0];
  val Array<float> c = [90.0, 0.0, 0.0, 91.0, 0.0, 0.0, 92.0];
  if !fp64_matmul_view_into(2,2,2,a,1,0,false,b,1,3,false,borrow! c,1,3) do return 1; fi
  if c[1] neq 13.0 || c[2] neq 16.0 || c[4] neq 13.0 || c[5] neq 16.0 do return 2; fi
  if fp64_matmul_view_into(2,2,2,a,1,0,false,b,1,3,false,borrow! c,1,0) do return 3; fi
  if fp64_matmul_view_into(2,2,2,a,1,0,false,b,1,3,false,borrow! c,1,1) do return 4; fi
  if fp64_matmul_view_into(2,2,2,a,1,0,false,b,1,3,false,borrow! c,3,3) do return 5; fi
  if fp64_matmul_view_into(2,2,2,a,1,0,false,b,1,5,true,borrow! c,1,3) do return 6; fi
  if fp64_view_fits(2,1,1,9223372036854775807,7,false) do return 7; fi
  if fp64_view_fits(2,1,-1,1,7,false) || fp64_view_fits(2,1,1,-1,7,false) do return 8; fi
  if c[0] neq 90.0 || c[3] neq 91.0 || c[6] neq 92.0 do return 9; fi
  if c[1] neq 13.0 || c[2] neq 16.0 || c[4] neq 13.0 || c[5] neq 16.0 do return 10; fi
  return 42;
}`,42);
  run(kernel+'\n'+model+'\n'+readFileSync('examples/xor_main.atto','utf8'),42);
  matrices();
  for(const seed of [3,31]){
    const source=training(seed);
    run(source,42);
    if(seed===3)for(const [before,after] of [
      ['z[i] * z[i]','z[i] + z[i]'],
      ['2.0 * z[i]','1.0 * z[i]'],
      ['w[i] - rate','w[i] + rate'],
      ['db[0] + out[i]','db[0] - out[i]']
    ]){
      const mutant=source.replace(before,after);
      assert.notEqual(mutant,source);
      run(mutant,7);
    }
  }
  for(const [code,body] of [
    ['E_BORROW','val Array<float> a = [1.0]; val Array<float> b = [2.0]; if fp64_matmul_into(1,1,1,a,false,b,false,borrow! a) do return 1; fi'],
    ['E_BORROW','val Array<float> a = [1.0]; val Array<float> b = [2.0]; val Array<float> c = [3.0]; if fp64_matmul_vjp_into(1,1,1,a,b,a,borrow! c,borrow! c) do return 1; fi'],
    ['E_MOVED','let a = [1.0]; let b = a; if a[0] eq b[0] do return 1; fi']
  ])run(kernel+'\npub fnc main(): int { '+body+' return 42; }',code);
  assert.equal(executed,74);
  assert.equal(rejected,3);
  console.log('FP64_DENSE_'+target.toUpperCase()+'_PASS guests=74 arena=1 views=1 standalone=1 products=64 pullbacks=64 seeds=2 gradients=264 updates=264 predictions=8 mutants=4 ownership_rejections=3');
}finally{rmSync(dir,{recursive:true,force:true});}
