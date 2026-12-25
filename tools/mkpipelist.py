# a game's pipeline list (setPipelineList) from recorded pipelines.keys files
import struct,sys
out=set()
for f in sys.argv[1:]:
    d=open(f,'rb').read(); m,v,n=struct.unpack_from('<3I',d); sz=(len(d)-12)//max(n,1)
    if m!=0x50524b56 or v not in (1,2) or sz!=24+16*24: print('skip',f,file=sys.stderr); continue
    for i in range(n):
        o=12+i*sz; h,b,na,k=struct.unpack_from('<QIIQ',d,o)
        out.add(f"{h:x} {b} {k:x} {na}"+''.join(' '+' '.join(map(str,struct.unpack_from('<IiiiII',d,o+24+j*24))) for j in range(na)))
print('// Made by tools/mkpipelist.py from recorded runs: pipelines to make before they are drawn with.\nstatic const char *const pipeDefaults[] = {'); [print(f'\t"{x}",') for x in sorted(out)]; print('};'); print(len(out),'pipelines',file=sys.stderr)
