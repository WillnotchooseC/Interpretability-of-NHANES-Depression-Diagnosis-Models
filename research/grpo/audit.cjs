// Retrospective analysis of archived question decompositions. No network or model calls.
'use strict';
const REV = '839070e16e62934343f6a1570f4b1325b7480b15';
function analyse(read) {
  const check = (ok, why) => { if (!ok) throw Error('Mismatch in ' + why); };
  const sum = a => a.reduce((s,x)=>s+x,0);
  const cnt = (a,fn) => a.filter(fn).length;
  const avg = a => sum(a) / a.length;
  const same = (x,y) => Math.abs(x-y)<1e-8;
  const questions = txt => {
    const out = [];
    for (const l of txt.trim().split('\n').map(x=>x.trim())) {
      const m = l.match(/^Sub-question:\s*(.+?)\s*#\s*Type:\s*(\w+)\s*$/);
      const q = m || l.match(/^Sub-question:\s*(.+)/);
      if (q) out.push({text:q[1].trim().toLowerCase().replace(/\s+/g,' '),
                       type:m ? m[2].toLowerCase() : 'unknown'});
    }
    return out;
  };
  // Port of the archived truncate_output. Do not feed it a second inference run.
  function truncate(txt) {
    const first = txt.split(/�|<\|im_start\|>|\x00|\nuser\n|\nassistant\n/)[0];
    const lines = first.split('\n');
    for (let i=lines.length-1; i>=0; i--) {
      if (/#\s*Type:\s*(searching|aggregation)/.test(lines[i]))
        return lines.slice(0,i+1).join('\n').trim();
    }
    return first.trim();
  }
  const duplicates = q => q.length - new Set(q.map(x=>x.text)).size;
  const base = read('data/exp1_base_train.json');
  const val = read('data/shared_val.json');
  const test = read('data/shared_test.json');
  const refs = test.map(x=>questions(x.output));
  const comparison = read('nhanes_model/comparison.json');
  const testSet = new Set(test.map(x=>x.input));
  check(test.length===100 && testSet.size===100,'unique test inputs');
  check(val.every(x=>!testSet.has(x.input)),'validation and test inputs');
  const trains = ['exp1_base','exp2_mix_replace','exp3_domain_expand',
                  'exp4_sqa_expand','exp5_sqa_large','exp1_base'];
  const rows = [], training = [], pairs = {}, results = {}, transformations = [];
  for (let id=1;id<=6;id++) {
    const key = 'exp'+id;
    const dir = 'nhanes_model/'+key+'/';
    const get = name => read(dir+name+'.json');
    const data = read('data/'+trains[id-1]+'_train.json');
    const inputs = new Set(data.map(x=>x.input));
    const hist = id===6 ? [] : get('training_history');
    const ev = hist.filter(x=>Number.isFinite(x.eval_loss)).sort((a,b)=>a.eval_loss-b.eval_loss);
    training.push({experiment:key,rows:data.length,unique_inputs:inputs.size,
      same_input_as_exp1:cnt(base,x=>inputs.has(x.input)),test_input_overlap:cnt(test,x=>inputs.has(x.input)),
      eval_loss_entries:ev.length,lowest_logged_eval_loss:ev[0]?.eval_loss??null,
      best_logged_step:ev[0]?.step??null,final_step:hist.at(-1)?.step??null});
    const pred = get('test_predictions'), both = get('metrics_both');
    const raw=get('raw/detailed_results'), trunc=get('truncated/detailed_results');
    check([pred,raw,trunc].every(x=>x.length===test.length),'length '+key);
    for (let j=0;j<test.length;j++) {
      for (const o of [pred[j],raw[j],trunc[j]])
        check(o.input===test[j].input && o.reference===test[j].output,key+' order/target');
      check(pred[j].prediction===raw[j].prediction,key+' saved raw');
      check(truncate(pred[j].prediction)===trunc[j].prediction,key+' truncation');
    }
    transformations.push({experiment:key,changed:cnt(raw,(x,j)=>x.prediction!==trunc[j].prediction),
      unchanged_text_flag_flips:cnt(raw,(x,j)=>x.prediction===trunc[j].prediction &&
        x.has_redundancy!==trunc[j].has_redundancy)});
    for (const [side,details] of [['raw',raw],['truncated',trunc]]) {
      const m=get(side+'/metrics'), name=key+'_'+side;
      results[name]=details;
      const parsed=details.map(o=>questions(o.prediction));
      details.forEach((o,j)=>{
        const p=parsed[j], r=refs[j], total=Math.min(p.length,r.length);
        check(o.count_ref===r.length && o.count_pred===p.length &&
          o.count_match===(p.length===r.length),name+' count');
        check(o.type_total===total && o.type_matches===cnt(r.slice(0,total),(x,k)=>x.type===p[k].type),name+' type');
        check(o.redundancy_count===o.redundant_pairs.length &&
          o.has_redundancy===(o.redundancy_count>0),name+' redundancy');
      });
      const s={n_samples:details.length, count_exact_match:cnt(details,o=>o.count_match),
        count_avg_pred:avg(parsed.map(p=>p.length)), count_avg_ref:avg(refs.map(q=>q.length)),
        count_over:cnt(details,o=>o.count_pred>o.count_ref), count_under:cnt(details,o=>o.count_pred<o.count_ref),
        redundancy_samples:cnt(details,o=>o.has_redundancy), redundancy_total:sum(details.map(o=>o.redundancy_count)),
        semantic_mean:avg(details.flatMap(o=>o.semantic_scores)),
        type_accuracy:100*sum(details.map(o=>o.type_matches))/sum(details.map(o=>o.type_total)),
        format_rate:100*cnt(details,o=>o.format_valid)/details.length};
      for (const [k,v] of Object.entries(s)) {
        check(same(m[k],v) && same(both[side][k],v),name+' '+k);
        if (side==='truncated') check(same(comparison[key][k],v),name+' comparison '+k);
      }
      rows.push({experiment:key,view:side,train_n:data.length,...s,
        literal_duplicate_cases:cnt(parsed,p=>duplicates(p)>0),
        extra_literal_occurrences:sum(parsed.map(duplicates)),
        duplicate_cases_on_unique_references:cnt(parsed,(p,j)=>duplicates(p)>0 && !duplicates(refs[j])),
        step1_restarts:cnt(details,o=>(o.prediction.match(/^\s*Step\s+1:/gm)||[]).length>=2),
        replacement_char_cases:cnt(details,o=>o.prediction.includes('�')),
        max_predicted:Math.max(...parsed.map(p=>p.length))});
    }
  }
  const a=results.exp1_raw, b=results.exp6_raw;
  const bad=b.map((o,j)=>o.count_match?-1:j).filter(j=>j>=0);
  check(bad.length===1,'number of count failures in exp6');
  const omit=bad[0];
  for (const [label,flag] of Object.entries({
    judged_redundancy:o=>o.has_redundancy,
    literal_duplicate:o=>duplicates(questions(o.prediction))>0,
    wrong_count:o=>!o.count_match
  })) {
    const tab={neither:0,exp6_only:0,exp1_only:0,both:0};
    a.forEach((o,j)=>tab[Object.keys(tab)[(flag(o)?2:0)+(flag(b[j])?1:0)]]++);
    pairs[label]=tab;
  }
  const cypher={}, summary=read('cypher_results/combined_metrics.json');
  for (const id of [1,5,6]) {
    const tag='exp'+id+'_test_predictions';
    const z=read('cypher_results/'+tag+'_cypher_eval.json');
    check(z.details.length===test.length && z.details.every((x,j)=>x.input===test[j].input &&
      x.prediction_truncated===results['exp'+id+'_truncated'][j].prediction &&
      x.num_subquestions===x.queries.length),'Cypher alignment '+tag);
    const totals=details=>{
      const qs=details.flatMap(x=>x.queries);
      return {total:qs.length,exec_success:cnt(qs,q=>q.exec_success),has_results:cnt(qs,q=>q.has_results)};
    };
    const full=totals(z.details);
    for (const [k,v] of Object.entries(full))
      check(v===z.metrics[k] && v===summary[tag][k],'Cypher '+tag+' '+k);
    cypher['exp'+id]={full,at_exp6_outlier:totals([z.details[omit]]),
      sensitivity_without_same_question:totals(z.details.filter((_,j)=>j!==omit))};
  }
  return {commit:REV, test_n:test.length,val_n:val.length,reference_subquestions:sum(refs.map(x=>x.length)),
    references_with_duplicates:cnt(refs,x=>duplicates(x)>0),
    training,rows,transformations,raw_paired_flags:pairs,
    identical_exp1trunc_and_exp6raw:cnt(results.exp1_truncated,(o,j)=>o.prediction===b[j].prediction),
    exp6_count_failure:{test_row_one_based:omit+1,ref:b[omit].count_ref,pred:b[omit].count_pred,
      judged_redundancy:b[omit].has_redundancy,literal_extras:duplicates(questions(b[omit].prediction))},
    cypher};
}

// Node.js 18+ with Git. Read a fixed list of JSON blobs at the archived revision.
// No checkout, local writes, network requests, package installations or model calls.
if (require.main===module) {
  const {execFileSync} = require('node:child_process');
  const repo=process.argv[2]||'.';
  const read=path=>JSON.parse(execFileSync('git',['--no-replace-objects','-C',repo,
    'cat-file','blob',REV+':'+path],{encoding:'utf8',maxBuffer:12*1024*1024,
      env:{...process.env,GIT_NO_LAZY_FETCH:'1',GIT_TERMINAL_PROMPT:'0'}}));
  const out=analyse(read);
  if (process.argv[3]==='--csv') {
    // All values in this fixed summary are numeric or simple alphanumeric labels.
    const fields=Object.keys(out.rows[0]);
    console.log(fields.join(','));
    for (const r of out.rows) console.log(fields.map(k=>r[k]).join(','));
  } else console.log(JSON.stringify(out,null,2));
}
