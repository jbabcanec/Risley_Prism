"""Make an isolated diagnostic copy; never alter an authoritative predicate."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
t=(HERE/'directed_magnitude_scan.cpp').read_text().replace('if(argc!=7)','if(argc!=10)')
at=t.index(' std::ifstream cube(');end=t.index(' size_t original=',at)
t=t[:at]+''' auto remaining=read_all<uint32_t>(argv[1]);
 for(size_t p=0;p<remaining.size();p++)if(uint64_t(remaining[p])>=uint64_t(M)*M*M||(p&&remaining[p]<=remaining[p-1]))throw std::runtime_error("invalid input keys");
'''+t[end:]
t=t.replace(' auto t=read_all<Range>(argv[2]);',''' int64_t cap1=std::stoll(argv[7]),cap2=std::stoll(argv[8]),cap3=std::stoll(argv[9]);
 if(cap1<0||cap2<0||cap3<0||std::max({cap1,cap2,cap3})>4096)throw std::runtime_error("hypothetical caps outside safe arithmetic bound");
 auto t=read_all<Range>(argv[2]);''')
t=t.replace('4096*bounds[i]+1024*bounds[j]+1024*bounds[k]','cap1*bounds[i]+cap2*bounds[j]+cap3*bounds[k]')
t=t.replace('directed_magnitude_integer_scan.v1','HYPOTHETICAL_CAPS_NO_PROOF.v1')
out=HERE/'hypothetical_magnitude_scan.cpp'
if out.exists():raise FileExistsError(out)
out.write_text('// Hypothetical caps only: no native exclusion is proved by this diagnostic.\n'+t)
