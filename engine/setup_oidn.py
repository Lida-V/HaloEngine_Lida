"""制作専用 Open Image Denoise。公式配布アーカイブを展開前に照合する。"""
from pathlib import Path
import hashlib,io,zipfile
from urllib.request import urlopen
root=Path(__file__).resolve().parents[1]/'work/lighting'
folder=root/'oidn-2.5.1.x64.windows'
url='https://github.com/RenderKit/oidn/releases/download/v2.5.1/oidn-2.5.1.x64.windows.zip'
digest='f11f91bc072a5e3a564515724cb72ab8fcfbc445c84a84c197ff9b16cc01396f'
if __name__=='__main__':
    if not (folder/'bin/OpenImageDenoise.dll').is_file():
        with urlopen(url,timeout=100) as remote:
            data=remote.read()
        if hashlib.sha256(data).hexdigest()!=digest: raise ValueError('配布元のSHA256と不一致')
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for item in archive.infolist():
                if not (root/item.filename).resolve().is_relative_to(folder.resolve()):
                    raise ValueError('展開先を確認してください')
            archive.extractall(root)
    print(folder, (folder/'bin/OpenImageDenoise.dll').is_file())
