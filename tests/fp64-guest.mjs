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
const kernel=readFileSync(new URL('../src/fp64_dense.atto',import.meta.url),'utf8');
const model=readFileSync(new URL('../examples/xor_sgd.atto',import.meta.url),'utf8');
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
    assert.equal(child.signal,null,child.stderr);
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
function training(seed,trainer=model,entry='train_xor'){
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
  return kernel+'\n'+trainer+`
pub fnc main(): int {
  val Array<float> x = ${array(samples.flat())};
  val Array<float> targets = ${array(labels)};
  val Array<float> w = ${array(initial.slice(0,24))};
  val Array<float> v = ${array(initial.slice(24,32))};
  val Array<float> bias = ${array([initial[32]])};
  val history = zeros(268);
  if !${entry}(x, targets, borrow! w, borrow! v, borrow! bias, borrow! history) do return 5; fi
  val Array<float> expected = ${array(trace)};
  for (let int i = 0; i < 268; set i <- i + 1) {
    if history[i] neq expected[i] do return 7; fi
  }
  for (let int i = 0; i < 24; set i <- i + 1) {
    if w[i] neq expected[231 + i] do return 8; fi
  }
  for (let int i = 0; i < 8; set i <- i + 1) {
    if v[i] neq expected[255 + i] do return 8; fi
  }
  if bias[0] neq expected[263] do return 8; fi
  return 42;
}`;
}

function cleanup(){rmSync(dir,{recursive:true,force:true});}
export {run, training, kernel, model, range, sum, fp, array, executed, rejected, target, cleanup};
