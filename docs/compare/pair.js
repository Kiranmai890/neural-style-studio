'use strict';
const get=id=>document.getElementById(id);
const scenes=['china','flower','tiger'];
const labels={student:'Fast preview',iterative:'VGG optimization'};
const answers=[],buttons=Array.from(document.querySelectorAll('[data-choice]'));
for(let i=scenes.length-1;i>0;i--){
  const j=Math.floor(Math.random()*(i+1));
  [scenes[i],scenes[j]]=[scenes[j],scenes[i]];
}
// Begin with a photograph so the two synthetic stress tests have context.
scenes.push('ramp','edges');
function results(){
  document.querySelector('h1').textContent='Your five comparisons';
  document.querySelector('main > p').textContent='The fast preview uses a small network trained on two images. The other method optimizes each image over 12 steps.';
  get('progress').textContent='Complete';
  const rows=answers.map(({scene,order,choice})=>{
    const pick=choice==='skip'?'Skipped':choice==='tie'?'Tie':labels[order[choice==='A'?0:1]];
    return '<tr><th>'+scene+'</th><td>'+labels[order[0]]+'</td><td>'+pick+'</td></tr>';
  });
  get('game').innerHTML='<table><thead><tr><th>Scene</th><th>Method A</th><th>Your choice</th></tr></thead><tbody>'+rows.join('')+'</tbody></table><p>These choices reflect your preferences on five scenes.</p><button id="again">Try again</button><a id="save" download="prism-choices.json">Save choices</a>';
  get('again').onclick=()=>location.reload();
  get('save').href=URL.createObjectURL(new Blob([JSON.stringify({version:1,answers},null,2)],{type:'application/json'}));
}
async function show(){
  const scene=scenes[answers.length];
  if(!scene)return results();
  buttons.forEach(b=>b.disabled=true);
  const order=Math.random()<.5?['student','iterative']:['iterative','student'];
  get('progress').textContent='Scene '+(answers.length+1)+' of 5';
  const images=[get('source'),get('left'),get('right')];
  ['input',...order].forEach((key,i)=>images[i].src=scene+'-'+key+'.png');
  try{
    await Promise.all(Array.from(document.images,img=>img.decode?img.decode():new Promise((resolve,reject)=>{
      if(img.complete)return img.naturalWidth?resolve():reject();
      img.onload=resolve;img.onerror=reject;
    })));
  }catch{
    get('note').textContent='The images could not load. Refresh the page to try again.';
    return;
  }
  buttons.forEach(button=>{
    button.disabled=false;
    button.onclick=()=>{
      answers.push({scene,order,choice:button.dataset.choice});
      show();
    };
  });
}
show();
