"""Run preparation, training and held-out evaluation from one command."""
import argparse
from pathlib import Path
from .config import DATA,SPLITS,ARTIFACTS
from .prepare import prepare
from .train import train
from .evaluate import evaluate

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zip",type=Path,help="Optional original dataset ZIP")
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--lr",type=float,default=.001)
    a=p.parse_args()
    prepare(DATA,SPLITS,a.zip)
    train(DATA,SPLITS/"manifest.csv",ARTIFACTS,a.epochs,a.batch_size,a.lr)
    evaluate(DATA,SPLITS/"manifest.csv",ARTIFACTS)

if __name__=="__main__":
    main()
