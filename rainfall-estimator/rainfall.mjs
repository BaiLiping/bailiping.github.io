import {comparison} from './comparison.mjs?v=lte-1';

const fmt=options=>new Intl.DateTimeFormat('en-GB',{timeZone:'Europe/Stockholm',...options});

async function getJSON(url,signal) {
  const response=await fetch(url,{signal,credentials:'omit',cache:'no-cache'});
  if (!response.ok) throw Error('HTTP '+response.status);
  return response.json();
}

comparison(getJSON,{
  stamp:fmt({day:'numeric',month:'short',year:'numeric',hour:'2-digit',minute:'2-digit'}),
  detailed:fmt({day:'numeric',month:'short',hour:'2-digit',minute:'2-digit',timeZoneName:'short'})
});
