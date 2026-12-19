'use strict';
const [palette,parts,count,encoded]=DATA_HERE;
const path=PATH_HERE;
const vs=`#version 300 es
in vec3 point;
in vec3 normal;
in vec3 albedo;
in vec3 slide;
in float upper;
uniform mat3 camera;
uniform mat3 waist;
uniform float angle;
uniform vec3 center;
uniform vec2 scale;
uniform vec2 pan;
uniform float explode;
out vec3 N;
out vec3 base;
void main(){
 mat3 r = abs(upper)>0.5 ? waist : mat3(1.0);
 vec3 q=point;
 if(abs(upper)>2.5){
    mat3 elbow=mat3(cos(angle),0.,-sin(angle),0.,1.,0.,sin(angle),0.,cos(angle));
    vec3 centerElbow=vec3(PIVOT_HERE);
    centerElbow.y*=sign(upper);
    q=centerElbow+elbow*(q-centerElbow);
    r=r*elbow;
 }
 vec3 p = camera*((abs(upper)>0.5?waist:mat3(1.0))*(q+slide*explode)-center);
 gl_Position=vec4(p.xy*scale+pan,-p.z/6000.,1.);
 N=camera*r*normal;
 base=albedo;
}`;
const fs=`#version 300 es
precision highp float;
in vec3 N;
in vec3 base;


out vec4 pixel;
void main(){
 vec3 n=normalize(N);
 vec3 l=normalize(vec3(-.57,.86,.55));
 float d=.51+.54*max(dot(l,n),0.)+.18*max(dot(n,vec3(.65,.45,.1)),0.);
 float gloss=pow(max(dot(n,normalize(l+vec3(0.,0.,1.))),0.),46.);
 float rim=pow(1.-abs(n.z),3.);
 vec3 reflection=reflect(vec3(0.,0.,-1.),n);
 float strip=exp(-156.*pow(abs(reflection.y-.63),2.));
 float spec=.17*gloss+.10*rim+.08*strip;
 float metal=step(.72,base.r)*step(.18,base.r-base.b);
 vec3 color=base*d+mix(vec3(spec),vec3(1.,.81,.56)*spec*2.2,metal);
 if(base.r<0.)color=vec3(1.);
 pixel=vec4(color,1.);
}`;
const configurations=[
 [[0,0,930],3150,2530,-.56,.27,'Eleve os braços para liberar o giro da cintura'],
 [[0,0,0],650,580,-.46,.3,'Fêmur esquerdo'],
 [[0,0,0],1060,870,2.2,.55,'Base hexápode'],
 [[0,0,1710],460,455,-.58,.17,'Visor e olhos'],
 [[676,-349,781],485,495,-.19,.21,'Mão direita e punho'],
 [[525,-812,471],1580,1260,-1.95,.25,'Perna R1 · quatro articulações'],
 [[0,0,1380],1300,1240,-.59,.16,'Torso e ombros'],
 [[353,-390,1110],1360,1340,-1.2,.14,'Braço direito · do ombro aos dedos']
];
async function loadGeometry(){
 const stream=new Blob([Uint8Array.from(atob(encoded),c=>c.charCodeAt(0))]).stream().pipeThrough(new DecompressionStream('deflate'));
 const data=await new Response(stream).arrayBuffer();
 return [new Float32Array(data,0,count*3),new Uint32Array(data,count*12)];
}
function geometry(pos,idx,mode,skins){
 let start=0,off=0;
 const out=new Float32Array(idx.length*13);
 for(const [nf,material,link,kind,tag,displace,cart,assembly] of parts){
  const begin=start;
  start+=nf*3;
  if((mode===1&&!cart)||(mode===2&&link!=='pelvis')||(mode===3&&link!=='head')||(!skins&&kind==='skin'))continue;
  if(mode===7&&!link.startsWith("right_"))continue;
  if(mode===4&&(!link.startsWith('right_')||['right_forearm','right_upper_arm'].includes(link)))continue;
  if(mode===5&&!link.startsWith('leg_R1_'))continue;
  if(mode===6&&!['head','neck_yaw','torso','left_upper_arm','right_upper_arm'].includes(link))continue;
  const color=palette[material].match(/../g).map(s=>parseInt(s,16)/255);
  if(material==='light')color[0]=-1;
  const arm=link.startsWith('left_')?1:link.startsWith('right_')?-1:0;
  const upper=(mode!==0&&mode!==7)||link==='pelvis'||link.startsWith('leg_')?0:arm?arm*(link.endsWith('upper_arm')?2:3):1;
  const slide=mode===0||mode===5?assembly:mode===4?[0,0,0]:mode===6?
    (link.endsWith('upper_arm')?[0,arm*180,0]:link==='head'?[0,0,275]:displace):displace;
  const center=mode===1?[386.85,505.43716,730]:mode===2?[0,0,730]:[0,0,0];
  const angle=mode===1?-.964290472:0;
  const c=Math.cos(angle),s=Math.sin(angle);
  const first=off;
  for(let i=begin;i<start;i+=3){
   const t=off;
   for(let j=i;j<i+3;j++){
    const k=idx[j]*3,x=pos[k]-center[0],y=pos[k+1]-center[1];
    out[off]=x*c-y*s;out[off+1]=x*s+y*c;out[off+2]=pos[k+2]-center[2];
    out.set(color,off+6);
    out[off+9]=slide[0]*c-slide[1]*s;out[off+10]=slide[0]*s+slide[1]*c;out[off+11]=slide[2];
    out[off+12]=+upper;off+=13;
   }
   const ax=out[t+13]-out[t],ay=out[t+14]-out[t+1],az=out[t+15]-out[t+2];
   const bx=out[t+26]-out[t],by=out[t+27]-out[t+1],bz=out[t+28]-out[t+2];
   let nx=ay*bz-az*by,ny=az*bx-ax*bz,nz=ax*by-ay*bx;
   const norm=Math.hypot(nx,ny,nz)||1;
   for(let j=t;j<off;j+=13){out[j+3]=nx/norm;out[j+4]=ny/norm;out[j+5]=nz/norm;}
  }
  if(nf>90){
   const nodes=new Map();
   for(let j=begin;j<start;j++){
    const t=first+(j-begin)*13;
    const x=out[t+3],y=out[t+4],z=out[t+5];
    let sets=nodes.get(idx[j]);
    if(!sets){sets=[];nodes.set(idx[j],sets);}
    let g=sets.find(v=>v.x*x+v.y*y+v.z*z>.79);
    if(!g){g={x,y,z,a:0,b:0,c:0,ids:[]};sets.push(g);}
    g.a+=x;g.b+=y;g.c+=z;g.ids.push(t);
   }
   for(const sets of nodes.values())for(const g of sets){
    const len=Math.hypot(g.a,g.b,g.c);
    for(const k of g.ids){out[k+3]=g.a/len;out[k+4]=g.b/len;out[k+5]=g.c/len;}
   }
  }
 }
 return out.subarray(0,off);
}
async function startApp(){
 const $=id=>document.getElementById(id),canvas=document.querySelector('canvas'),gl=canvas.getContext('webgl2',{antialias:true});
 if(!gl)throw Error('WebGL 2 indisponível');
 const [pos,idx]=await loadGeometry();
 const prog=gl.createProgram();
 for(const [type,src] of [[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]){
  const sh=gl.createShader(type);gl.shaderSource(sh,src);gl.compileShader(sh);
  if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(sh));
  gl.attachShader(prog,sh);
 }
 gl.linkProgram(prog);if(!gl.getProgramParameter(prog,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(prog));
 gl.useProgram(prog);gl.enable(gl.DEPTH_TEST);
 gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());
 ['point','normal','albedo','slide','upper'].forEach((name,i)=>{
  const a=gl.getAttribLocation(prog,name);
  gl.enableVertexAttribArray(a);gl.vertexAttribPointer(a,i===4?1:3,gl.FLOAT,false,52,i*12);
 });
 const uniform=n=>gl.getUniformLocation(prog,n);
 let mode=0,az,el,zoom,dx,dy,n,drag,timer;
 function draw(){
  const w=Math.max(1,Math.round(canvas.clientWidth*Math.min(devicePixelRatio,2))),h=Math.max(1,Math.round(canvas.clientHeight*Math.min(devicePixelRatio,2)));
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
  gl.viewport(0,0,w,h);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  const i=+$('path').value;
  $('yaw').disabled=mode!==0 || i!==path.length-1;
  if($('yaw').disabled)$('yaw').value=0;
  $('step').textContent=Math.round(path[i]*180/Math.PI)+'°';
  $('lift').textContent=i===path.length-1?'Baixar braços':'Elevar braços';
  $('msg').textContent=mode===0&&i===path.length-1?'Braços elevados · giro da cintura liberado':configurations[mode][5];
  gl.uniform1f(uniform('angle'),path[i]);
  const s=Math.sin(az),c=Math.cos(az),e=Math.sin(el),d=Math.cos(el),angle=+$('yaw').value*Math.PI/180;
  const f=+$('sep').value/100;
  const [center,width,height]=configurations[mode];
  const vertical=mode===0?Math.max(height,3100*Math.abs(e)+1100*Math.abs(d)):height;
  const ratio=Math.min(w/(width+[710,850,1000,575,0,510,690,0][mode]*f),h/(vertical+[720,360,620,465,0,340,600,0][mode]*f))*zoom;
  gl.uniformMatrix3fv(uniform('camera'),false,[-s,-c*e,c*d,c,-s*e,s*d,0,d,e]);
  gl.uniformMatrix3fv(uniform('waist'),false,[Math.cos(angle),Math.sin(angle),0,-Math.sin(angle),Math.cos(angle),0,0,0,1]);
  gl.uniform2f(uniform('scale'),2*ratio/w,2*ratio/h);gl.uniform2f(uniform('pan'),dx,dy);
  gl.uniform3f(uniform('center'),center[0]-(mode===1?-205:0),center[1],center[2]-(mode===0?530*e*d:0)+(mode===7?260*i/(path.length-1):0)+(mode===0?222:mode===6?85:0)*f);
  gl.uniform1f(uniform('explode'),f);
  gl.drawArrays(gl.TRIANGLES,0,n);
  $('p').textContent=$('sep').value+'%';$('a').textContent=$('yaw').value+'°';
 }
 function rebuild(){
  const data=geometry(pos,idx,mode,true);
  gl.bufferData(gl.ARRAY_BUFFER,data,gl.STATIC_DRAW);n=data.length/13;
  $('msg').textContent=configurations[mode][5]+' · '+(n/3).toLocaleString('pt-BR')+' triângulos';
  draw();
 }
 function setView(a,e){az=a;el=e;zoom=1;dx=dy=0;}
 function select(m){
  mode=m;setView(configurations[m][3],configurations[m][4]);
  $('path').max=path.length-1;$('path').value=0;
  $('lift').disabled=$('path').disabled=m!==0&&m!==7;
  $('sep').disabled=[1,2,4,7].includes(m);$('sep').value=0;$('yaw').value=0;$('yaw').disabled=m!==0;
  for(const b of document.querySelectorAll('[data-mode]'))b.classList.toggle('active',+b.dataset.mode===m);
  rebuild();
 }
 for(const b of document.querySelectorAll('[data-mode]'))b.onclick=()=>select(+b.dataset.mode);
 for(const [id,a,e] of [['front',0,0],['side',-Math.PI/2,0],['top',0,Math.PI/2],['iso',-.59,.29]])$(id).onclick=()=>{setView(a,e);draw()};
 $('lift').onclick=()=>{
  $('path').value=+$('path').value===path.length-1?0:path.length-1;
  draw();
 };
 $('dark').onchange=draw;
 $('reset').onclick=()=>select(mode);$('path').oninput=$('sep').oninput=$('yaw').oninput=window.onresize=draw;
 canvas.onpointerdown=ev=>{canvas.setPointerCapture(ev.pointerId);drag=ev};
 canvas.onpointermove=ev=>{
  if(!drag)return;
  let x=ev.clientX-drag.clientX,y=ev.clientY-drag.clientY;
  if(ev.shiftKey){dx+=2*x/canvas.clientWidth;dy-=2*y/canvas.clientHeight}
  else{az-=.009*x;el=Math.max(-1.57,Math.min(1.57,el+.009*y))}
  drag=ev;draw();
 };
 canvas.onlostpointercapture=()=>drag=null;
 canvas.onwheel=ev=>{ev.preventDefault();zoom=Math.max(.3,Math.min(10,zoom*Math.exp(-.001*ev.deltaY)));draw()};
 select(0);
}
if(typeof document!=='undefined')startApp().catch(e=>{document.querySelector('canvas').hidden=true;document.getElementById('msg').textContent=e.message+' · Consulte as vistas em renders/.'});
