import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {run, training, kernel, model, range, sum, fp, array, executed, rejected, target, cleanup} from './fp64-guest.mjs';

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

  // Enumerate the real coordinates in row-major order. A sequential
  // counter is independent of the kernel's multiply-add recurrence.
  val Array<int> shape = [2,3,4];
  val Array<int> coords = [0,0,0];
  val Array<float> cube = ${array(range(24))};
  if fp64_numel(shape) neq 24 do return 9; fi
  let int expected_index = 0;
  for (let int plane = 0; plane < shape[0]; set plane <- plane + 1) {
    coords[0] = plane;
    for (let int row = 0; row < shape[1]; set row <- row + 1) {
      coords[1] = row;
      for (let int col = 0; col < shape[2]; set col <- col + 1) {
        coords[2] = col;
        if fp64_row_major_index(shape, coords, cube.size) neq expected_index do return 10; fi
        set expected_index <- expected_index + 1;
      }
    }
  }
  if expected_index neq 24 do return 11; fi
  coords[1] = 1;
  coords[2] = 2;
  if !fp64_set_at(shape, coords, borrow! cube, -5.5) do return 12; fi
  if cube[18] neq -5.5 do return 13; fi
  // An out-of-range last coordinate would alias the next row.
  coords[2] = 4;
  if fp64_set_at(shape, coords, borrow! cube, 99.0) do return 14; fi
  coords[2] = -1;
  if fp64_set_at(shape, coords, borrow! cube, 99.0) do return 15; fi
  coords[2] = 4294967296;
  if fp64_set_at(shape, coords, borrow! cube, 99.0) do return 16; fi
  coords[2] = 2;
  val Array<int> short_rank = [1,1];
  if fp64_set_at(shape, short_rank, borrow! cube, 99.0) do return 17; fi
  if fp64_set_at(shape, coords, borrow! dest, 99.0) do return 18; fi
  if fp64_row_major_index(shape, coords, 25) neq -1 do return 19; fi
  let float large = 1.0;
  for (let int power = 0; power < 1024; set power <- power + 1) { set large <- large * 2.0; }
  if fp64_set_at(shape, coords, borrow! cube, large) do return 20; fi
  if dest[0] neq 17.0 do return 21; fi
  val Array<float> intact = ${array(range(24).map(i=>i===18?-5.5:i))};
  for (let int cell = 0; cell < cube.size; set cell <- cell + 1) {
    if cube[cell] neq intact[cell] do return 22; fi
  }

  val Array<int> scalar = [];
  if fp64_numel(scalar) neq 1 || fp64_row_major_index(scalar, scalar, 1) neq 0 do return 23; fi
  if !fp64_set_at(scalar, scalar, borrow! dest, 8.0) do return 24; fi
  if dest[0] neq 8.0 do return 25; fi
  val Array<int> edge = [2147483647,2147483647,0];
  if fp64_numel(edge) neq 0 || fp64_row_major_index(edge, coords, 0) neq -1 do return 26; fi
  if fp64_set_at(edge, coords, borrow! empty, 99.0) do return 27; fi
  edge[0] = 0;
  edge[2] = -1;
  if fp64_numel(edge) neq -1 do return 28; fi
  edge[2] = 9223372036854775807;
  if fp64_numel(edge) neq -1 do return 29; fi
  edge[0] = 2147483647;
  edge[2] = 2147483647;
  if fp64_numel(edge) neq -1 do return 30; fi
  val Array<int> capacity_shape = [268435455];
  if fp64_numel(capacity_shape) neq 268435455 do return 31; fi
  capacity_shape[0] = 268435456;
  if fp64_numel(capacity_shape) neq -1 do return 32; fi
  val Array<int> max_rank = [${range(32).map(()=>1).join(',')}];
  val Array<int> too_many = [${range(33).map(()=>1).join(',')}];
  if fp64_numel(max_rank) neq 1 || fp64_numel(too_many) neq -1 do return 33; fi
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
  console.log('FP64_DENSE_'+target.toUpperCase()+'_PASS guests=74 rank3_offsets=24 arena=1 views=1 standalone=1 products=64 pullbacks=64 seeds=2 gradients=264 updates=264 predictions=8 mutants=4 ownership_rejections=3');
}finally{cleanup();}
