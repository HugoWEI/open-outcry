# 3. Reference generation — separate environment, no legacy xcodec2 package
from IPython.display import Audio, display
REFS = Path("/kaggle/working/synthetic-refs")
REFS.mkdir(parents=True, exist_ok=True)
LLASA_ENV = ROOT / "llasa-env"
if not (LLASA_ENV / "bin/python").exists():
    run([MAMBA, "create", "-y", "-p", LLASA_ENV, "-c", "conda-forge",
         "python=3.11", "pip"], env=env)

def llasa_py(*args):
    run([MAMBA, "run", "-p", LLASA_ENV, "python", *args], env=env)

llasa_py("-m", "pip", "install", "torch==2.6.0", "torchaudio==2.6.0",
         "--index-url", "https://download.pytorch.org/whl/cu124")
llasa_py("-m", "pip", "install", "transformers==5.20.1", "soundfile", "numpy")
llasa_py("-c", "import torch; from transformers import Xcodec2Model; assert torch.cuda.is_available(); print('Native codec import and CUDA OK')")
urlretrieve("https://raw.githubusercontent.com/HugoWEI/open-outcry/cc19d4382ce6b2dde09002bb3d18f0903c8d583e/tools/generate_synthetic_refs_native.py",
            ROOT / "generate_synthetic_refs_native.py")
llasa_py(ROOT / "generate_synthetic_refs_native.py", "--out", REFS, "--count", "6")
refs = sorted(REFS.glob("reference-*.wav"))
assert refs, "No usable synthetic reference clips. Check the output above."
for path in refs:
    print(path.name)
    display(Audio(filename=str(path), autoplay=False))
print("Choose a filename for the next cell.")
