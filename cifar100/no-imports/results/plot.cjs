// Run from results/: node plot.cjs <scores.tsv >accuracy.svg
(async () => {
  let input = '';
  for await (const chunk of process.stdin) input += chunk;
  const rows = Object.fromEntries(input.trim().split('\n').slice(1).map(line => {
    const [split, id, bytes, hits, total, accuracy] = line.split('\t');
    return [split+'/'+id, {bytes:+bytes, p:hits/total, accuracy}];
  }));
  const selected = [
    ['py17','Python'], ['wasm42','Wasm'], ['py167','Python'], ['cooccur','Python'],
    ['pairs256','Native'], ['pairs1024','Native'], ['rules','Native'], ['photos','Native']
  ];
  const ink='#142F3A', gray='#45616D', green='#006D55', rust='#A23D22';
  const bg='#FCFBF7', grid='#D4DDDA';
  const test=id=>rows['test/'+id];
  const color=id=>id==='rules'?green:id==='photos'?rust:ink;
  const fmt=n=>n.toLocaleString('en-US');
  const mb=id=>(test(id).bytes/1e6).toFixed(2)+' MB';
  const title=test('rules').accuracy+' on CIFAR-100 in '+mb('rules');

  const svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1800" height="1080" viewBox="0 0 1800 1080" role="img" aria-labelledby="title description">',
    '<title id="title">'+title+'</title>',
    '<desc id="description">CPU classifiers trained and run without imports or kernel ridge regression. The chart plots official test accuracy against deployed file size on a log scale. The table gives both validation and test results. Only the last classifier uses training images at inference.</desc>',
    '<rect width="1800" height="1080" fill="'+bg+'"/>',
    '<style>text {font-family: system-ui, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif; font-variant-numeric: tabular-nums} .label {stroke:'+bg+';stroke-linejoin:round;stroke-width:7px;paint-order:stroke}</style>'];
  function text(x,y,label,size=26,col=ink,weight=400,anchor='start',attrs='') {
    svg.push('<text x="'+x+'" y="'+y+'" font-size="'+size+'" font-weight="'+weight+'" fill="'+col+'" text-anchor="'+anchor+'" '+attrs+'>'+label+'</text>');
  }
  function line(x,y,endX,endY,col=grid,width=1) {
    svg.push('<path d="M'+x+' '+y+' L'+endX+' '+endY+'" fill="none" stroke="'+col+'" stroke-width="'+width+'"/>');
  }

  text(70,77,'CIFAR-100    /    CPU ONLY    /    NO IMPORTS OR KERNEL RIDGE REGRESSION',27,gray,650,'start','xml:space="preserve" letter-spacing="1.4"');
  text(65,197,title,105,ink,700,'start','letter-spacing="-3"');
  text(72,265,'That includes the program and all its learned rules. It needs no training photos to classify a new image.',34,gray);
  line(72,319,1728,319,grid,2);

  const x0=145, x1=900, top=425, bottom=804;
  const x=b=>x0+(x1-x0)*(Math.log10(b)-2.7)/5.4;
  const y=p=>bottom-(bottom-top)*p;
  text(74,379,'Official test accuracy',30,ink,650);
  for (let k=0;k<=4;k++) {
    const h=y(k/4);
    line(x0,h,x1,h,grid);
    text(x0-16,h+8,(25*k)+'%',23,gray,400,'end');
  }
  const ticks=['1 KB','10 KB','100 KB','1 MB','10 MB','100 MB'];
  ticks.forEach((label,i)=>{
    const p=x(10**(3+i));
    line(p,bottom,p,bottom+7,gray);
    text(p,bottom+37,label,23,gray,400,'middle');
  });
  text((x0+x1)/2,892,'Deployed file size (log scale)',26,gray,550,'middle');

  // Label only a few points. The adjacent table gives all exact values.
  function label(id,label1,label2,dx,dy,anchor) {
    const col=color(id), {bytes,p}=test(id), u=x(bytes)+dx, v=y(p)+dy;
    text(u,v,label1,29,col,650,anchor,'class="label"');
    if(label2)text(u,v+31,label2,24,col,400,anchor,'class="label"');
  }
  label('wasm42',test('wasm42').accuracy,fmt(test('wasm42').bytes)+' B Wasm',20,20,'start');
  const mid=test('pairs256'), mx=x(mid.bytes), my=y(mid.p);
  line(mx-15,my-14,mx-5,my-5,gray,1.5);
  label('pairs256',test('pairs256').accuracy+' at 21 KB','',-16,-18,'end');
  label('rules',test('rules').accuracy,mb('rules'),-17,-48,'end');
  label('photos',test('photos').accuracy,'Includes 50k training photos',15,55,'end');
  for(const [id] of selected){
    const {bytes,p}=test(id), u=x(bytes), v=y(p);
    const mark=id==='photos'?
      '<path d="M'+u+' '+(v-16)+' l16 16 l-16 16 l-16 -16 Z"':
      '<circle cx="'+u+'" cy="'+v+'" r="'+(id==='rules'?14:10)+'"';
    svg.push(mark+' fill="'+color(id)+'" stroke="'+bg+'" stroke-width="3"/>');
  }

  // The table and plot use the same test deployments.
  const cols=[1197,1242,1546,1712];
  ['Deployed bytes','Runtime','Validation','Test'].forEach((h,i)=>
    text(cols[i],379,h,25,gray,650,i===1?'start':'end'));
  line(992,401,1728,401,grid,2);
  selected.forEach(([id,host],i)=>{
    const base=446+58*i, r=test(id), strong=id==='rules'||id==='photos';
    if (strong) svg.push('<rect x="980" y="'+(base-38)+'" width="755" height="55" rx="8" fill="'+(id==='rules'?'#DFEFE8':'#F9E8DF')+'"/>');
    [fmt(r.bytes),host,rows['val/'+id].accuracy,r.accuracy].forEach((s,c)=>{
      text(cols[c],base,s,c===1?28:32,strong?color(id):ink,
           c===3||strong?650:400,c===1?'start':'end');
    });
  });
  line(72,933,1728,933,grid,2);
  text(72,971,'Only the last row uses training photos at inference. Its 45k-photo validation build is '+(rows['val/photos'].bytes/1e6).toFixed(2)+' MB. Its test run used 41.2 GiB peak RAM.',25,ink,500);
  text(72,1002,'Sizes exclude the OS and runtime. KB = 1,000 bytes. The Wasm port reproduces every prediction of the 1,704 B Python version.',23,gray);
  text(72,1032,'Validation (5k) was used for tuning. This round’s test predictions were frozen before scoring. Earlier KRR work used the same test set (10k).',23,gray);
  text(72,1061,'Code and per-image predictions at github.com/Trinkle23897/beating-neural-nets/tree/main/cifar100/no-imports',22,gray);
  svg.push('</svg>');
  console.log(svg.join('\n'));
})();
