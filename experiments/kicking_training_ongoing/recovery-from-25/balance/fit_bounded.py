from pathlib import Path
code=Path(__file__).with_name('fit.py').read_text().replace("HERE/'labels'","HERE/'bounded-labels'").replace("mpc-small","bound-small").replace("mpc-full","bound-full").replace("mpc-strong","bound-strong").replace("HERE/'fit.json'","HERE/'fit-bounded.json'")
exec(compile(code,'fit.py','exec'))
