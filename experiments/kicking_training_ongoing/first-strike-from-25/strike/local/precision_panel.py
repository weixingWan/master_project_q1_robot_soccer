from panels import *
PANELS['precision-check']=(18380000,[6,10,7,22,6,13,7,11,6,18,7,14,6,4,7,10,6,19,7,17,6,23,7,8,6,15,7,11,6,20,7,2],'train')
if __name__=='__main__':
    import sys
    if sys.argv[1]=='record':
        evaluate('local-confirm','false-positive-replay',BASE,True)
    else:evaluate('precision-check',sys.argv[1],BASE if sys.argv[1]=='parent' else HLOC/(sys.argv[1]+'.pt'))
