"""Package local reviewed code into an offline notebook for a private Kaggle run."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ocr_utils import HANDWRITING_OCR_PROMPT

out = Path(sys.argv[1])
out.mkdir(parents=True,exist_ok=True)
script = Path(__file__).with_name('train_candidate.py').read_text()
code = '''
from pathlib import Path
import subprocess,sys,os,tarfile,hashlib,json
manifest, = Path('/kaggle/input').glob('**/folio-cache/folio-runtime.json')
data = json.loads(manifest.read_text())
assert data['revision']=='b5b904c3fcdc7541adf2a2bb219b0ed95288c794'
assert data['python']==list(sys.version_info[:2])
with (manifest.parent/'runtime.tar').open('rb') as src:
    assert hashlib.file_digest(src,'sha256').hexdigest()=='5a5bb140542c81327cc24bbd96e3cf306e941094c6bf5551587d3ad116cd2948'
    src.seek(0)
    with tarfile.open(fileobj=src,mode='r:') as arc:
        arc.extractall('/tmp/deps',filter='data')
''' + f'''
Path('/tmp/train_candidate.py').write_text({script!r})
Path('/tmp/raw_prompt.txt').write_text({HANDWRITING_OCR_PROMPT!r})
subprocess.run([sys.executable,'-u','/tmp/train_candidate.py'],check=True,
               env=dict(os.environ,PYTHONPATH='/tmp/deps',USE_TF='0',USE_FLAX='0',HF_HUB_OFFLINE='1'))
'''
compile(code,'pilot','exec')
nb = dict(nbformat=4,nbformat_minor=4,metadata={'kernelspec':dict(name='python3',display_name='Python 3',language='python')},
          cells=[dict(cell_type='code',source=code.splitlines(True),outputs=[],execution_count=None,metadata={})])
owner = 'shivanshtiwari907/'
meta = dict(id=owner+'folio-ocr-v2-pilot',title='Folio OCR V2 Pilot',code_file='pilot.ipynb',language='python',
            kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=False,
            dataset_sources=[owner+'exam-ocr-8b-model',owner+'folio-ocr-corrections-pilot'],
            kernel_sources=[owner+'folio-runtime-qwen8b'],competition_sources=[],model_sources=[],
            machine_shape='NvidiaTeslaT4')
(out/'kernel-metadata.json').write_text(json.dumps(meta))
(out/'pilot.ipynb').write_text(json.dumps(nb))
