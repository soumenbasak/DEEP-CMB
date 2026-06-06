import os

# --- Edit BASE if you want cache/data on another disk ---
#BASE = "/media/soumen/TOSHIBA/WORK/TAUNETSPH/tauttosnet_EBmap"
BASE = "/media/soumen/TOSHIBA/WORK/TAUNETSPH/TEST/tauttosnet_EBmap"
##BASE = os.path.dirname(os.path.abspath(__file__))

DBDIR     = os.path.join(BASE, "DB")
DATADIR   = os.path.join(BASE, "Data")
OUTPUTDIR = os.path.join(BASE, "outputs")

for _d in (DBDIR, DATADIR, OUTPUTDIR):
    os.makedirs(_d, exist_ok=True)
