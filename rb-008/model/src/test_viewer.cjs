const io=require('node:fs'), assert=require('node:assert/strict');
const script=io.readFileSync('viewer.html','utf8').split('<script>')[1].split('</script>')[0];
eval(script+`
(async()=>{
 const [pos,idx]=await loadGeometry();
 assert(pos.every(Number.isFinite));
 assert(idx.every(i=>i<count));
 for(const [type,src] of [['vert',vs],['frag',fs]]){
   io.writeFileSync(require("node:path").join(process.env.TMPDIR||"/tmp","rb08-orbita."+type),src);
   console.log(type,'exported');
 }
 for(let mode=0;mode<configurations.length;mode++)for(const skins of [true]){
   const data=geometry(pos,idx,mode,skins);
   assert(data.length && data.every(Number.isFinite));
   if(mode===0&&skins)assert.equal(data.length,idx.length*13);
   console.log(mode,skins,data.length/39,'triangles');
 }
})()`);
