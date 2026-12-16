import {expect,it,vi} from 'vitest';
import {api} from './client';

it('preserves class ids when fetching subsequent image pages',async()=>{
 const pages=[[{id:'a',class_ids:[]}],[{id:'b',class_ids:['stick','coal']}]];
 const fetchPage=vi.fn().mockImplementation(async()=>Response.json({items:pages.shift(),total:2}));
 vi.stubGlobal('fetch',fetchPage);
 try{
  expect(await api.listImages('ds')).toEqual([{id:'a',class_ids:[]},{id:'b',class_ids:['stick','coal']}]);
  expect(fetchPage.mock.calls.map(call=>call[0])).toEqual([
   '/api/datasets/ds/images?offset=0&limit=500','/api/datasets/ds/images?offset=1&limit=500',
  ]);
 }finally{vi.unstubAllGlobals();}
});
