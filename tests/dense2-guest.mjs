import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,mkdtempSync,rmSync,existsSync} from 'node:fs';
import {spawnSync} from 'node:child_process';
import {join,resolve} from 'node:path';
import {tmpdir} from 'node:os';
import {pathToFileURL} from 'node:url';
const [mode,exe]=process.argv.slice(2);
assert.ok(['llvm','wasm','js'].includes(mode));
const js=mode==='js'?await import(pathToFileURL(resolve(exe)).href):null;
const work=mkdtempSync(join(tmpdir(),'atto-dense2-'));
let seq=0,executions=0;
function invoke(bin,args){
 const p=spawnSync(bin,args,{encoding:'utf8',timeout:60000,maxBuffer:4*1024*1024});
 assert.ifError(p.error);assert.equal(p.signal,null);assert.notEqual(p.status,null);return p;
}
function compile(s){
 const id=seq++,src=join(work,'case'+id+'.atto'),out=join(work,'case'+id+(mode==='llvm'?'.ll':'.wasm'));
 writeFileSync(src,s);
 return {p:invoke(resolve(exe),[src,'-o',out,...(mode==='llvm'?['--emit-llvm']:[])]),out};
}
async function execute(s,want){
 if(js){
  const code=js.compileProgramV2(s);
  const guest=await import('data:text/javascript;charset=utf-8,'+encodeURIComponent(code)+'#'+(++seq));
  assert.equal(guest.main(),BigInt(want));executions++;return;
 }
 const {p,out}=compile(s);assert.equal(p.status,0,p.stderr);
 if(mode==='wasm'){
  const bytes=readFileSync(out);assert.ok(WebAssembly.validate(bytes));
  const mod=new WebAssembly.Module(bytes);assert.deepEqual(WebAssembly.Module.imports(mod),[]);
  const g=new WebAssembly.Instance(mod,{});assert.equal(g.exports.main(),BigInt(want));if(g.exports.panic_code)assert.equal(g.exports.panic_code.value,0);executions++;
 }else for(const opt of ['-O0','-O2']){
  const bin=out+opt,cc=invoke('clang',['-Wno-override-module',opt,'-x','ir',out,'-o',bin]);assert.equal(cc.status,0,cc.stderr);
  const g=invoke(bin,[]);assert.equal(g.status,want,g.stderr);assert.equal(g.stdout,'');executions++;
 }
}
const source=readFileSync(new URL('../src/dense2_checked_scalar.atto',import.meta.url),'utf8');
const layout=readFileSync(new URL('../src/tensor_layout.atto',import.meta.url),'utf8');
const cap=2147483647n;
function expected(rows,cols,length,row,col){
 if(rows<0n||cols<0n||length<0n||rows>cap||cols>cap||length>cap||rows*cols!==length||row<0n||col<0n||row>=rows||col>=cols)return -1n;
 return row*cols+col;
}
function byteExpected(rows,cols,length,width,capacity,row,col){
 const idx=expected(rows,cols,length,row,col);
 if(![1n,2n,4n,8n].includes(width)||capacity<0n||capacity>cap||idx<0n||length*width!==capacity)return -1n;
 return idx*width;
}
const cases=[];
function index(...args){cases.push(['dense2_index('+args.join(', ')+')',expected(...args)])}
function bytes(...args){cases.push(['dense2_byte_offset('+args.join(', ')+')',byteExpected(...args)])}
for(let r=0n;r<=3n;r++)for(let c=0n;c<=3n;c++)for(let i=-1n;i<=r;i++)for(let j=-1n;j<=c;j++){
 index(r,c,r*c,i,j);
 for(const w of [1n,2n,4n,8n])bytes(r,c,r*c,w,r*c*w,i,j);
}
for(const args of [
 [cap,1n,cap,cap-1n,0n],[1n,cap,cap,0n,cap-1n],
 [cap,cap,cap,0n,0n],[0n,cap,0n,0n,0n],
 [cap+1n,0n,0n,0n,0n],[-1n,0n,0n,0n,0n],
 [9223372036854775807n,9223372036854775807n,1n,0n,0n],
 [1n,1n,-9223372036854775808n,0n,0n],[2n,3n,5n,0n,0n],[2n,3n,7n,0n,0n],
 [2n,3n,6n,9223372036854775807n,0n],[2n,3n,6n,0n,-9223372036854775808n]
])index(...args);
for(const args of [
 [1n,cap,cap,1n,cap,0n,cap-1n],
 [1n,cap,cap,8n,cap,0n,0n],
 [1n,cap,cap,8n,cap*8n,0n,0n],
 [1n,1n,1n,0n,0n,0n,0n],
 [1n,1n,1n,3n,3n,0n,0n],
 [1n,1n,1n,8n,7n,0n,0n],
 [1n,1n,1n,8n,9n,0n,0n],
 [1n,1n,1n,9223372036854775807n,8n,0n,0n],
 [2n,3n,6n,8n,48n,1n,2n],
 [2n,3n,5n,8n,40n,1n,2n]
])bytes(...args);
function fixture(code,entries){return code+'\npub fnc main(): int {\n'+entries.map(([expr,want])=>'if '+expr+' neq '+want+' then return 7; fi').join('\n')+'\nreturn 42;\n}\n'}
const layouts=[];
function add(name,args,want){layouts.push([name+'('+args.join(', ')+')',BigInt(want)])}
for(const a of [0n,1n,2n,3n,cap,cap+1n,-1n])for(const b of [0n,2n,cap])
for(const c of [0n,3n,cap])for(const w of [1n,2n,3n,4n,8n]){
 const size=a*b*c*w;
 const valid=a>=0n&&a<=cap&&w!==3n&&size<=cap;
 add('dense3_bytes',[a,b,c,w],valid?size:-1n);
}
for(let p=-1;p<=2;p++)for(let r=-1;r<=3;r++)for(let c=-1;c<=4;c++){
 const i=Array.from({length:24},(_,n)=>[Math.floor(n/12),Math.floor(n/4)%3,n%4].join()).indexOf([p,r,c].join());
 add('dense3_offset',[2,3,4,8,192,p,r,c],i<0?-1:i*8);
}
for(const capacity of [-1,0,191,193])add('dense3_offset',[2,3,4,8,capacity,0,0,0],-1);
// Enumerate all addresses instead of repeating the guest's corner test.
for(const rs of [-4,-1,0,1,3,4])for(const cs of [-2,-1,0,1,2])for(const base of [0,4,8]){
 const cells=Array.from({length:6},(_,i)=>base+Math.floor(i/3)*rs+(i%3)*cs);
 const ok=cells.every(x=>x>=0&&x<9);
 const bands=groups=>groups.every((a,i)=>groups.slice(i+1).every(b=>
   Math.max(...a)<Math.min(...b)||Math.max(...b)<Math.min(...a)));
 const rows=[cells.slice(0,3),cells.slice(3)];
 const cols=[0,1,2].map(j=>[cells[j],cells[j+3]]);
 const writable=ok&&new Set(cells).size===6&&(bands(rows)||bands(cols));
 for(let i=0;i<6;i++)add('view2_nonoverlap_index',[9,base,2,3,rs,cs,Math.floor(i/3),i%3],writable?cells[i]:-1);
 for(let i=0;i<6;i++)add('view2_read_index',[9,base,2,3,rs,cs,Math.floor(i/3),i%3],ok?cells[i]:-1);
}
for(const [args,want] of [
 [[1,0,1,1,0,0,0,0],0],[[4,3,1,4,0,-1,0,3],0],[[4,0,4,1,1,0,3,0],3],
 [[4,0,4,1,0,0,2,0],-1],[[4,0,1,4,0,0,0,1],-1],
 [[8,0,2,3,3,2,0,0],-1], // injective but interleaved
 [[6,0,2,3,1,2,1,2],5],[[6,5,2,3,-3,-1,1,1],1]
])add('view2_nonoverlap_index',args,want);
for(const args of [[9,0,0,2,1,1,0,0],[9,0,2,2,1,1,0,2],[9,0,2,2,1,1,-1,0],
 [9,0,cap,cap,cap,cap,0,0],[9,0,1,1,-9223372036854775808n,1,0,0],
 [9,0,1,1,1,9223372036854775807n,0,0]])add('view2_read_index',args,-1);
try{
 for(let i=0;i<layouts.length;i+=48)await execute(fixture(layout,layouts.slice(i,i+48)),42);
 for(const [before,after,expr,want] of [
  ['rs > dc &&','rs >= dc &&','view2_nonoverlap_index(5,0,2,3,2,1,0,0)',-1n],
  ['origin + dr + dc >= length','origin + dr + dc > length','view2_read_index(4,0,2,2,2,2,0,0)',-1n],
  ['plane * rows','plane * cols','dense3_offset(2,3,4,8,192,1,1,1)',136n],
  ['count * width >','count + width >','dense3_bytes(1,1,268435456,8)',-1n]
 ]){
   const changed=layout.replace(before,after);assert.notEqual(changed,layout);
   await execute(fixture(changed,[[expr,want]]),7);
 }
 for(let i=0;i<cases.length;i+=80)await execute(fixture(source,cases.slice(i,i+80)),42);
 // Mutate coordinate guard: a row crossing would be mistaken for an adjacent row.
 const mutant=source.replace('col >= cols','col > cols');assert.notEqual(mutant,source);
 await execute(fixture(mutant,[['dense2_index(2, 3, 6, 0, 3)',-1n]]),7);
 await execute(fixture(source,[['dense2_index(2, 3, 6, 1, 2)',4n]]),7);
 const wrongCapacity=source.replace('if length * width neq capacity then return -1; fi','');
 assert.notEqual(wrongCapacity,source);
 await execute(fixture(wrongCapacity,[['dense2_byte_offset(2, 3, 6, 8, 7, 1, 2)',-1n]]),7);
 console.log('ATTO_DENSE2_LAYOUT_PASS mode='+mode+' checks='+(cases.length+layouts.length)+' executions='+executions+' mutants=7');
}finally{rmSync(work,{recursive:true,force:true});}
