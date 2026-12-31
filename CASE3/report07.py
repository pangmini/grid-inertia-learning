import json,os,base64,io,sys,time
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
os.chdir(root.parent)
path=root/'07_tcn_sampling_rate.ipynb'
original=path.read_bytes()
book=json.loads(original)
import numpy as np,pandas as pd
from IPython.display import Markdown
dest=root/'results/07'
whole=pd.read_csv(root/'results/04/cv_rows.csv')
ek=whole.Ek.to_numpy()
ids=whole.row_id.to_numpy()
fold=whole.fold.to_numpy()
target=whole.case.between(6,10).to_numpy()
rates=[10,20,30,60,120]
seeds=list(range(2026,2031))
with np.load(root/'results/06/wave_models.npz') as old:
    base=np.stack([old[f'TCN 80|{seed}|무작위'] for seed in seeds])
plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':105})
blue,teal,orange,red,grey='#245e9c','#007663','#c56820','#a73545','#667688'
ctx=globals().copy()
count=0
for cell in book['cells']:
    if cell['cell_type']!='code':continue
    count+=1
    if count<5:continue
    print('cell',count,flush=True)
    outputs=[]
    cell['outputs']=outputs
    cell['execution_count']=count
    def show():
        buf=io.BytesIO()
        plt.savefig(buf,format='png',bbox_inches='tight')
        outputs.append({'output_type':'display_data','data':{'image/png':base64.b64encode(buf.getvalue()).decode()},'metadata':{}})
        plt.close()
    plt.show=show
    def display(value):
        data={'text/plain':str(value)}
        if hasattr(value,'to_html'):data['text/html']=value.to_html()
        if hasattr(value,'_repr_markdown_'):data['text/markdown']=value._repr_markdown_()
        outputs.append({'output_type':'display_data','data':data,'metadata':{}})
    ctx['display']=display
    import contextlib
    logs=io.StringIO()
    with contextlib.redirect_stdout(logs):
        exec(''.join(cell['source']),ctx)
    if logs.getvalue():outputs.append({'output_type':'stream','name':'stdout','text':logs.getvalue()})
print(ctx['summary'].round(2).to_string(),flush=True)
if original==path.read_bytes():
    import nbformat
    nbformat.validate(nbformat.from_dict(book))

    temporary=dest/'sampling.tmp'
    temporary.write_text(json.dumps(book,ensure_ascii=False,indent=1),encoding='utf8')
    if original==path.read_bytes():
        temporary.replace(path)
