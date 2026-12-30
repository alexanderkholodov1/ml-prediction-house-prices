/* shared pieces of the charts */
const C=D.run.homes.map((c,i)=>({i,p:c[0],s:c[1],t:c[2],at:c[3],ac:c[4],d:c[5],b:c[6],e:c[7],y:c[8],g:c[9],u:c[10],k:c[11],la:c[12],lo:c[13]}));C.forEach(c=>{c.a=c.ac??c.at;c.m=c.a?c.p/c.a:null});
const pc=(v,d=1)=>fmt(v,d)+' %',thousands=v=>!v?'0':v>=1e6?fmt(v/1e6,v%1e6?1:0)+' M':fmt(v/1e3)+'k';
/* the homes the model was tested on: real price, prediction, type, sector and percentage error */
const TESTED=D.run.test.map((c,i)=>({i,p:c[0],q:c[1],t:c[2],s:c[3],e:100*Math.abs(c[1]-c[0])/c[0]}));
/* test homes at given places of the error ranking, so that the ones shown are not all easy or all hard */
const spread=Q=>{const O=[...TESTED].sort((a,b)=>a.e-b.e),E=Q.map(q=>O[Math.round(q*(O.length-1))]);return E.sort((a,b)=>a.i-b.i)};
/* round marks for an axis from 0 to mx */
const ticks=(mx,n=5)=>{const b=mx/n,e=10**Math.floor(Math.log10(b)),p=[1,2,2.5,5,10].map(z=>z*e).find(z=>z>=b);return Array.from({length:Math.floor(mx/p)+1},(_,i)=>i*p)};
/* frame with axes: returns X, Y and the margins */
function frame(s,o){const L=o.l??46,B=o.b??34,T=o.t??12,R=o.r??14,f=o.lx?Math.log:x=>x,g=o.ly?Math.log:x=>x,x0=scale(f(o.x[0]),f(o.x[1]),L,s.W-R),y0=scale(g(o.y[0]),g(o.y[1]),s.H-B,T),X=v=>x0(f(v)),Y=v=>y0(g(v)),q=el('g',{},s);
 (o.ty||[]).forEach(v=>{el('line',{x1:L,x2:s.W-R,y1:Y(v),y2:Y(v),class:'gridline'},q);el('text',{x:L-6,y:Y(v)+4,'text-anchor':'end',txt:(o.fy||fmt)(v)},q)});
 (o.tx||[]).forEach(v=>el('text',{x:X(v),y:s.H-B+16,'text-anchor':'middle',txt:(o.fx||fmt)(v)},q));
 el('line',{x1:L,x2:s.W-R,y1:s.H-B,y2:s.H-B,class:'axis'},q);if(o.nx)el('text',{x:(L+s.W-R)/2,y:s.H-3,'text-anchor':'middle',txt:o.nx},q);if(o.ny)el('text',{x:4,y:Math.max(11,T-6),txt:o.ny},q);
 return {X,Y,L,R,T,B,x1:s.W-R,y1:s.H-B}}
/* horizontal bars: rows {n,v,c,tip,sd,on}; o {max,min,f,ref,labelW} */
function bars(h,F,o={}){F.forEach(f=>f.tip??=`<b>${f.n}</b><br>${f.tx||(o.f||fmt)(f.v)}`);const s=surface(h),labelW=o.labelW||Math.min(190,s.W*.4),mn=o.min||0,mx=o.max||Math.max(...F.map(f=>f.v))*1.02,X=scale(mn,mx,labelW,s.W-(o.r||66)),f=s.H-(o.ref!=null?20:0),a=Math.min(o.rowH||44,f/F.length);
 F.forEach((r,n)=>{const y=n*a,g=el('g',r.tip?{tip:r.tip}:{},s);el('rect',{x:0,y,width:s.W,height:a,fill:'transparent'},g);el('text',{x:labelW-8,y:y+a/2+4,'text-anchor':'end',class:'lb',txt:r.n},g);const z=X(Math.max(mn,Math.min(0,r.v))),w=X(r.v);
  el('rect',{x:Math.min(z,w),y:y+a*.16,width:Math.max(1.5,Math.abs(w-z)),height:a*.68,rx:Math.min(5,a*.2),class:r.c||'fa'},g);if(r.sd)el('line',{x1:X(r.v-r.sd),x2:X(r.v+r.sd),y1:y+a/2,y2:y+a/2,class:'st','stroke-width':1.3},g);
  el('text',{x:Math.max(z,w,r.sd?X(r.v+r.sd):0)+7,y:y+a/2+4,class:'value',txt:r.tx||(o.f||fmt)(r.v)},g);if(r.on){g.style.cursor='pointer';g.onclick=r.on}});
 if(o.ref!=null){const x=X(o.ref);el('line',{x1:x,x2:x,y1:0,y2:F.length*a,class:'st','stroke-dasharray':'5 4','stroke-width':1.3},s);s.insertBefore(s.lastChild,s.firstChild);el('text',{x:Math.min(x,s.W-60),y:F.length*a+15,'text-anchor':'middle',txt:o.nref||''},s)}
 return {s,X,a,labelW}}
/* histogram */
function histo(h,V,o){const s=surface(h),[a,b]=o.x,n=o.n||40,k=Array(n).fill(0),cl=v=>Math.min(n-1,Math.max(0,Math.floor((v-a)/(b-a)*n)));V.forEach(v=>k[cl(v)]++);const M=frame(s,{...o,y:[0,Math.max(...k)*1.06],l:o.l??20});
 k.forEach((q,i)=>{const x=a+(b-a)*i/n,z=a+(b-a)*(i+1)/n;if(q)el('rect',{x:M.X(x)+.7,y:M.Y(q),width:Math.max(1,M.X(z)-M.X(x)-1.4),height:M.y1-M.Y(q),class:o.c?o.c((x+z)/2):'fa',tip:o.tip?o.tip(x,z,q):`${q} cases`},s)});
 return {s,...M,dash:(v,t,c='sr',anchor='start',down=0)=>{el('line',{x1:M.X(v),x2:M.X(v),y1:Math.min(M.T,4+down),y2:M.y1,class:c,'stroke-width':2.2},s);if(t)el('text',{x:M.X(v)+(anchor==='end'?-6:6),y:14+down,'text-anchor':anchor,class:'value',txt:t},s)}}}
const path=P=>'M'+P.map(p=>p.map(v=>v.toFixed(1)).join(',')).join('L');
/* text over a colored fill: white in light, almost black in dark */
const over=()=>document.documentElement.dataset.theme==='dark'?'#07122a':'#fff';
const homeName=c=>`<b>${usd(c.p)}</b> · ${TYPE[c.t]} · ${SECT[c.s]}<br>${fmt(c.a)} m² · ${fmt(c.d)} bed. · ${fmt(c.b,c.b%1?1:0)} bath.<small>Home ${c.i}</small>`;
