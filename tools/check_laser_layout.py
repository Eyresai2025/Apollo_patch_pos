"""Run using Apollo's Python environment; no hardware or model needed."""
import sys
import tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import Qt
from src.Pages.repeatability_page import RepeatabilityPage

app=QApplication(sys.argv)
with tempfile.TemporaryDirectory() as temp:
    p=RepeatabilityPage(temp,temp,temp)
    p.show()
    # Reserve 220 px for Apollo sidebar and 120 px for OS/header.
    for w,h in [(1280,720),(1366,768),(1600,900),(1920,1080),(2560,1440),(3840,2160),(1024,768),(800,600)]:
        cw,ch=w-220,h-120
        for mode in [0,1]:
            p.resize(cw,ch);p.mode.setCurrentIndex(mode);app.processEvents()
            expected=Qt.Vertical if cw<740 else Qt.Horizontal
            assert p.splitter.orientation()==expected,(w,h,'orientation')
            assert p.width()<=cw and p.height()<=ch,(w,h,'minimum layout larger than available')
            for widget in [p.start,p.cancel,p.open_btn,p.splitter]:
                assert widget.isVisible() and widget.width()>0 and widget.height()>0,(w,h,widget)
            print(f'PASS simulated content {cw}x{ch}, mode={p.mode.currentText()}')
    p.close()
print('Standalone layout checks complete. Verify full Apollo shell and Windows DPI manually.')
