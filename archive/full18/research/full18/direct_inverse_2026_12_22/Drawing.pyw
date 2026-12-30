"""Double-click on Windows to open the drawing solver."""
if __name__=="__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
    try:
        from research.full18.direct_inverse_2026_12_22.drawing import main
        main()
    except Exception as exc:
        from tkinter import messagebox
        messagebox.showerror("Wedge could not start",f"{type(exc).__name__} — {exc}")
