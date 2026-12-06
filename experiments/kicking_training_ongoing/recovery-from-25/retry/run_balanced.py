from panel import PANELS,run,HERE,INCUMBENT
if __name__=='__main__':
    PANELS['retry-balanced']=(16285000,[6,7,12,13,8,9,10,11,18,19,20,21,22,23,0,4,6,7,12,13,6,7,12,13],'validation')
    run('retry-balanced','retry-balanced',HERE/'retry-balanced.pt')
    run('retry-balanced','parent',INCUMBENT)
