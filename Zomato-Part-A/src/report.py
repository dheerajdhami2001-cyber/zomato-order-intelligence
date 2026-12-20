from pathlib import Path
import pandas as pd


def table(rows, columns=None, digits=5):
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows, columns=columns)
    return df.to_markdown(index=False, floatfmt=f".{digits}g")


def report(name, *sections):
    body = "\n\n".join(str(s).strip() for s in sections if str(s).strip()) + "\n"
    path = Path("reports", name + ".md")
    path.parent.mkdir(exist_ok=True)
    path.write_text(body)
    print(body)
