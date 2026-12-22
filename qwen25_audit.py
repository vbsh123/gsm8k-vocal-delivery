"""Run from gsm8k-vocal-delivery with the original Python. No GPU or result writes."""
import os
import sys
from pathlib import Path
from statistics import mean

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path.cwd()))
import qwen25_l20 as follow
import qwen25_reverse as sweep

def check(ok, message):
    if not ok:
        raise ValueError(message)

def main():
    root = sweep.OUT
    read = sweep.scoring.read
    out = root/'neutral'
    sys.path.insert(0, str(root/'packages-v1'))
    os.environ['NLTK_DATA'] = str(root/'nltk')
    ev = sweep.ifeval.official_scorer(root/'release')
    bank, groups, hashes = sweep.plan()
    protocol = read(root/'protocol.json')
    check(protocol == sweep.protocol(groups, protocol['torch']), 'Changed run settings')
    receipt = sweep.digest(root/'protocol.json')
    fit = sweep.digest(root/'fit.json')
    check(read(root/'fit.json')['protocol']==receipt, 'Fit belongs to another protocol')
    layer = follow.test_setup(groups)
    task = follow.OUT/'ifeval'
    spec = read(task/'protocol.json')
    check(spec['items']=={q:[q,''] for q in groups['test']} and spec['layer']==layer
          and spec['original_fit']==fit and spec['parent']==receipt, 'Changed follow-up')
    vector = sweep.digest(task/'vector.json')
    check(read(task/'vector.json')['protocol']==sweep.digest(task/'protocol.json'), 'Bad vector receipt')
    errors = []
    def rows(phase):
        data = []
        settings = read(out/phase/'settings.json')
        check(settings['ids']==groups[phase] and settings['fit']==fit and layer in settings['layers'], phase)
        for i,q in enumerate(groups[phase],1):
            base = sweep.control(q,receipt)
            rev = read(out/phase/f'L{layer:02d}'/f'{q}.json')
            check(base and (rev['q'],rev['layer'],rev['fit'],rev['start'])==(q,layer,fit,'neutral'),q)
            arms = {0:base,-1:rev}
            if phase=='test':
                for s in (0,-1,1):
                    r = read(follow.answer_path('ifeval',q,s))
                    check((r['key'],r['q'],r['strength'],r['protocol'],r['order'])==(q,q,s,vector,''),f'Wrong arm {q} {s}')
                    if s==1:
                        arms[s] = r
                    elif any(r[k]!=arms[s][k] for k in ('response','scores')):
                        errors.append(('copied response or score',q,s))
            item = {}
            for s,r in arms.items():
                score = sweep.instruction_score(bank[q],r['response'],ev)
                if score!=r['scores']:
                    errors.append(('rescoring',q,s))
                check(0<len(r['token_ids'])<=1024,f'Token count {q} {s}')
                item[s] = (int(score['strict']['prompt']),r['token_ids'])
            data.append(item)
            if phase=='test' and item[0][0]!=item[-1][0]:
                print(i,q,'win' if item[-1][0] else 'loss',','.join(bank[q]['instruction_id_list']))
        return data

    def report(name, data, s=-1):
        base = sum(d[0][0] for d in data)
        edit = sum(d[s][0] for d in data)
        wins = sum(d[s][0]>d[0][0] for d in data)
        loss = sum(d[s][0]<d[0][0] for d in data)
        changed = sum(d[s][1]!=d[0][1] for d in data)
        lengths = [round(mean(len(d[a][1]) for d in data),1) for a in (0,s)]
        print(name, f'{s:+}', len(data), base, edit, wins, loss, changed, *lengths)
    dev, test = rows('dev'), rows('test')
    print('group strength N neutral edited wins losses tokensChanged meanLen0 meanLenEdit')
    report('dev1-106',dev[:106])
    report('dev107-128',dev[106:])
    report('dev',dev)
    for s in (-1,1):
        report('test1-61',test[:61],s)
        report('test62-254',test[61:],s)
        report('test',test,s)
    print('Checked',2*len(dev)+3*len(test),'answers. Mismatches',len(errors),errors[:20])
    if errors:
        raise SystemExit(1)

if __name__=='__main__':
    main()
