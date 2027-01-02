import assert from 'node:assert/strict';
import {mkdtempSync, readFileSync, rmSync, writeFileSync, existsSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join,resolve} from 'node:path';
import {spawnSync} from 'node:child_process';

const compiler=resolve(process.argv[2]);
const dir=mkdtempSync(join(tmpdir(),'atto-training-'));
const kernel=readFileSync('src/fp64_dense.atto','utf8');
const model=readFileSync('examples/xor_sgd.atto','utf8');
let executed=0, rejected=0;
function run(source,expected){
  const file=join(dir,'case.atto'), out=join(dir,'case.wasm');
  writeFileSync(file,source);
  rmSync(out,{force:true});
  const p=spawnSync(compiler,[file,'-o',out],{encoding:'utf8',timeout:20000});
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
  assert.equal(executed,71);
  assert.equal(rejected,3);
  console.log('FP64_DENSE_WASM_PASS products=64 pullbacks=64 seeds=2 gradients=264 updates=264 predictions=8 mutants=4 ownership_rejections=3');
}finally{rmSync(dir,{recursive:true,force:true});}
