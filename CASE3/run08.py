from pathlib import Path
import json,sys,io,base64,time,contextlib,os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat as nb
root=Path(__file__).resolve().parent
os.chdir(root)
path=root/'08_tcn_fixed_receptive_field.ipynb'
dest=root/'results/08'
dest.mkdir(exist_ok=True)
state=dest/'progress.txt'
book=nb.read(path,4)
expected=path.read_bytes()
ctx={'_background08':True}
mode=sys.argv[1]
def render(first,last):
    global expected
    for i,c in enumerate(book.cells):
        if c.cell_type!='code': continue
        n=(i+1)//2
        if not first<=n<=last:continue
        out=[]
        c.outputs=out
        c.execution_count=n
        def show():
            buf=io.BytesIO()
            plt.savefig(buf,format='png',bbox_inches='tight')
            out.append(nb.v4.new_output('display_data',data={'image/png':base64.b64encode(buf.getvalue()).decode()}))
            plt.close()
        def display(v,**kw):
            data={'text/plain':str(v)}
            if hasattr(v,'to_html'):data['text/html']=v.to_html()
            if hasattr(v,'_repr_markdown_'):data['text/markdown']=v._repr_markdown_()
            out.append(nb.v4.new_output('display_data',data=data))
        plt.show=show
        ctx['display']=display
        logs=io.StringIO()
        with contextlib.redirect_stdout(logs):
            exec(c.source,ctx)
        if logs.getvalue():out.append(nb.v4.new_output('stream',name='stdout',text=logs.getvalue()))
    nb.validate(book)
    if mode!='test' and path.read_bytes()==expected:
        temp=dest/'output.tmp'
        temp.write_text(nb.writes(book),encoding='utf8')
        temp.replace(path)
        expected=path.read_bytes()
if mode=='wait':
    queued=dest/'queued.lock'
    queued.touch(exist_ok=False)
    print('Waiting for 07',flush=True)
    while len(list((root/'results/07').glob('tcn80_*_fold?.npz')))<100:
        time.sleep(60)
    time.sleep(30)
    queued.unlink(missing_ok=True)
    if [c.source for c in nb.read(path,4).cells]!=[c.source for c in book.cells]:
        state.write_text('Notebook edited during wait. Start training manually.',encoding='utf8')
        sys.exit()
    lock=dest/'running.lock'
    lock.touch(exist_ok=False)
    try:
        render(1,2)
        def refresh():
            global ctx
            training=ctx
            ctx=training.copy()
            try:
                render(4,7)
            finally:
                ctx=training
        ctx['_refresh08']=refresh
        ctx['display']=lambda *a,**k:None
        exec(book.cells[5].source.replace('TRAIN=False','TRAIN=True'),ctx)
        state.write_text('125/125 complete',encoding='utf8')
        render(3,7)
    except Exception as e:
        state.write_text(str(e),encoding='utf8')
        raise
    finally:
        lock.unlink(missing_ok=True)
elif mode=='preview':
    render(1,7)
    print('preview complete')
elif mode=='test':
    import tempfile
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        render(1,1)
        ctx['dest']=ctx['prev']=Path(tmp)
        render(2,3)
        import numpy as np
        for h in ctx['rates']:
            for j,s in enumerate(ctx['seeds']):
                for k in range(5):
                    m=ctx['fold']==k
                    np.savez(Path(tmp)/f'tcn80_{h}hz_{s}_fold{k}.npz',ids=ctx['ids'][m],pred=ctx['base'][j,m],history=[[1.,.4],[.3,.5]],best=1,epochs=2,seconds=1)
        render(4,7)
        assert ctx['summary'].hits.eq(788).all() and ctx['comparison'].delta_pp.eq(0).all()
        print('identity test passed')
