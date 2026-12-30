"""ByteHand demo and dataset evaluation on RGB hand crops.

Install dependencies with:
    python -m pip install numpy==1.26.4 Pillow==10.2.0

Run the bundled example:
    python main.py --image assets/hand.jpg --output demo.png

Evaluate the FreiHAND split:
    bash scripts/download_eval_data.sh freihand
    python main.py --dataset freihand --model 16KB
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

EXAMPLE = Path(__file__).resolve().parent / "assets" / "hand.jpg"

# Number of crops, annotated joints and correct predictions in the paper.
REFERENCE = {
    "freihand": (3960, 83160, {"1kb": 27500, "16kb": 46108}),
    "wholebody": (3956, 82749, {"1kb": 17558, "16kb": 24532}),
}


# The two published models are embedded verbatim.
# fmt: off
# Program 1kb
from numpy import*
def predict(X):r,g,b=X.T*1.;z=exp(r_[.5:64]*1j*pi/32);u=outer(r_[3:7],z);l,h=gradient(2*(r+b)+3*g);t=l*l+h*h;i,j=int_([8+u.real,8+u.imag]);f=lambda a:a.reshape(16,4,16,4).mean((1,3))[i,j];v=f(100*(l+1j*h)**2/(t+2500))/z**2;x=r_[f(100*(t>6400)),f(2*(r-g)),v.real,v.imag];x=30*tanh((x.T-x.mean(1)).T/30);a=array([*b"P4i7PQMQ(P',IPRDMVNTESE?N6J6KZiZ*M6h4M@q[FX<N<e:Vr/PJHWD-05BZE/OvTuTlKQN56PG)-JlfWpWpTsJ;MZhHM`MM3n7SQSmMKNZHW.5WNKrKrfv2ZM?M<YNl6k7h?P4KNCOHNIA2MNM6VI3.Q3607U-77jMdVd_ac`kWNMMFM<KQGFD?B4@M@D=<<3>J=B:<838Dm-]8OA@J8R-PL\\MdMkMSU]VcUjVObXa^_g^JjQkVi]h?I09;?E<M@UCLPWY^]fcLQWX^]fcJPSW[]ccGSNYY``eGvmcbUXDL<<4T?H8?869RCEA<A4BORCN<N5KL]D[?Z9WL1o<iKgXb`]lRUG[>^5aLN@R8U/XJB@G7I/MK:C;;<5="])-38;g=fft.rfft((a[:160,None]//[1,3,9,27]%3-1).reshape(5,-1,8));b=g.conj();g[:,-4:]*=-1;h=fft.irfft((fft.rfft(x)[:,:5]*r_[b,g]).sum(1),64);p=(a[160:]-40).reshape(5,-1,2)@[1,1j];p=r_[p,p.conj()];w=exp((h-h.max())/(x.std()+1)*0.6+(p[:,:1]*z).imag/12);y=w@z@p[:,1:];return .5+c_[y.real,y.imag]/w.sum()/80
predict_1kb = predict

# Program 16kb
from numpy import*
m=maximum
n=None
O=array
I=arange
_=lambda a,*s:a.reshape(s)
def U(x,f):
 t=[(i,a-35,j)for i,a in enumerate(f,35)for j in range(a-35)]
 z=0;l=[]
 for i in x:z=z*92+i-35
 while z>9999:i,a,j=t[z%len(t)];z=z//len(t)*a+j;l+=[i]
 return O(l)
A=U(rb"&KH\'uHH~WS0/WBVX[ob$/lK}uyZNnk0(#</#n6UP6Up;W,4x`qCdcSPoP`{8pF'rW9~I9$34c2C1KcF3ilFDHT>;XR2HNmYcb2~Kjf%8wJZE5_Wy]-qaq.Tp5Mvn-X4s1[n@@`@zJQ)Y*ITEx%B:Zvq>YcQ3++}`xG&1uS%#8B]|.]yr;[aiQM.Q3Mahc-[AMx@gaxX#:~rY--U+ChPmh2\pDkFQ\M>upnzcR_(0|+`I-e&#so|iU2C.54_BLpxQ=j`VC\Z4DQF>{7,,rjTe4V'b:\Pcp>(E>a6p(Giqe<p'Y5s,Hne3(icTHoNT=E\nBq63Q><ougf[}_Ibd9}Ya'oZrC@7-H_3bl+\-]MAo?t~O.cq$@NRadl?@Jf#u{XrtE1Wb35)JH-?&nk$la['fR.+Xxm9/]#Tp$-~&eVC7b<IC7K1r)OfEA.NQ[Jbx*3d^-=(_<go63{g=$5APzxLj]S@f:iO#pN\:et|2MnaFU:1irW1D2691$g?6@pH(J9ZOoS#6GZzs%N%)aMpu.^-AYrwFY8_I_RO}<5[oDIkce`G$}=3ZWA0t1Q2-f+-}(>0iiEezkETd'q:7|BXFD6_`;b:,`S~no7h{L)xH8FX3B8&Lc5KK6C9XHh<Jv=:z:GIHsg7d8z%5rIQgjUe%;z$={;Tj~On.\']/pT7R{z(x'sd'ST6%e~p:9Ig)/1mYs|bpu'i1/Kjb@$**69=}meb0\#ov=|F#TV+q6LwN>a6uQ9[.xsh5[d?rP-`b2Hs2`T>LEBFU@8aO|u>Fe`?=gBpc)5};)l]]Cs_aV%Kd~npZi7lgdSws$X4\f4RdtZajti|+9Q1|=+s:w;$EsZ?hJ)&;Ql*lDaESji[vmO0wh4<o^RpyP=J]Q9h>)2]I)~Oq1*4HPqQamAFZVM85il~9DTm2eu?,mknVEt{)Xs@[VqNW3.~(2$mddAElijN\mn1J4xeDW/xT`J}EW'^)Oj_@sJCa&J'l?cvK9*M>-bl+FV?){S#2V~;\G'.;J7`)>IlFH2s&>,($~}S~ME1ki>miNDw6V}{bC5US{Px$.y=d/|lnJz8nLv]S]<SMkf7fHg$s0-%U-ZU(NdklinGRnwy7DoiEW49Gj;=15;x|j`g~XH}va>:JhuK&bYJ|i$zTX}us2b{u76eB59X2R+gNsY3K~ufRo0(|eWdsk^.Pa{G,2Lixj}$h2[b_Gg(TBD(%XO,Z*S2aaq7ge5QUC#LQ0ZkKXCJ*{=c`a_3G5]4(Zu2JC#={\:.D){bU@C&-ihm.pLP?;u)p{Oa|=U9}]>dU'BVD<PS&DuClPG/0e|>UBBlzZN9b\o&jNZJNd<i4X$P2Sb@/Q%-k(Ppg[9Tf=cz'\'I54`8?dhCKG>=mL@.|O'TMT\Z.<#lA-PmDl$sRnc<Uuo7N%fi5js&%qtOd1I_MNBwiz'i+i#B#spa%phXS#edYWGaT(>Xh[6:4Nj;qyfq|Sh&MY$'&>K<^*mV^^76Tx\FzNzxa.mfU|lk2O6S[vzMG=`z>NvssF7gHhd@fa>lU#=vo~t}=mzrd\QjBFLzU@YYCDZk}H}c`u5E)SQTf*$R?hv0_A((8buc>bc)V$Pr&5*I`0T6I`:/\0n$]}i=yOqDV}?+\t_%tU'Seq42Wd#accs{v=>P5eKExg^$L:%0=.yqp|i8>ZL-<bp6;t_i3M_Q~A(%+TmK(KEWa^gEW89o*=up,}%AYme?%P:RVhmpSFy)-G,R\g`vk#@u_qL;MS`|xldfG;_Vz#%+eJs>[+X,qN?Wa%uWeT/N\k7e%Bh,4sYe3w:Q>xU-9u,86p^53@jZIoY^#JI}iWMrQaVv}$U5wjo^R/de%;hf'og56aL/;+:**Yp%mlKhLE[FKtEzE+$u`O)4pF#Qe{:'/{@%qdZTimnJVcAD{\W((*#-5a?K~&+LXm[e]r7,\/LW.+v=tM%U|^T4NeWt;CPph3>ggKv*,dhs%hUv$X_QS$9L:pxkC`7xr3XCUZ.:mHJ$jR^,*eGxD[u7(AefGmYv'CTvK~8^n6hLqi~B*sf_`%SjhEz/JYg4\RMDn*mwbP#p~P(}Q[R'$Sn}/|kg2WBnU@d'9]K.4;L4UW9rYyxJ#378|nO-G&'@kSd27sPS[Du5'wyD#^ua'=.FI8bt%bDWfOJ(Se_N58q@&@9Q8Yg=E_Z*A}U]>G'Ge:'B:Rw\m>C4pe;Iq1%T,,j(4h)RL5HM.ia}py8ZrX=E;hY&k_DUmjuCPn}-=z&fZts@drJ}c_@[B{9DsM0`P)J{lxjTnVJpw7(|`1S_~4}<\D@@yrU6tS/pq)$@$'Xv^DUF^<~?P]6;(baam6B&J/XBSw-]O;M=+^7d8@0nj&j6jg(?N4iiqQ^8R[KyMl;W%bVSM|>4=b%a~o4%AZXG_d$y2/<}PJm5x=#~<'3^EZ])U.Gm3lx*=8ZS|kD+bS}8fm4%.(qViybe%g9_D$.UMhM,eime@L=IMHT/_av=tFC$9D[`9/Fx<@&V`MF%gnHgirqL9*2e-=z{cQ34ZV])2baktHOzqIGc~E.F{HEGR[R-p7G^[O4CMgR0)IdH*JbO;a2vVi}9I?f}QqV.mYSelCG,X;Q(>SkHcD#68j8WCnz;iQU'([NlwY]ff}4@N]ED.En.CC^]_*'UmjT]&{7}O{lf-ePwUqqo4hx2$WABN5U.}o`@3OcDJDcjPi{A?qs5n@qmMIXq6&BDNow,qdzPz?dTeRc)4?NQhp;o;xC#Ve:d81:0\EXTI~k[SAD7\zn4&9PJhjf%>I4bsHE]ioym[nx$Nn5Sq64YK32ID8A}0H{=-{ebRh:/3x'<Dh8%oZ5(|G~Rw~%@n{v=A4lNjJh&jeV>#V+Lj|..Aw(alLaV?o*[;Rrn<iGYoS`ko3'}<^j,V3slZjyv(E\LbuF_40CH<js?:Q'OfqwL%}U>c=T)~&b93,[|Ki_VDp[*re#{7V():c/BV5n1)|e\^roA:[TXRsI1K-T>j%1lGeE8KtaI7|+cJ3vl{hA*&:A9ehm-i<Py]7tB%?(tV2E#^`&v,{H1gmxBcMp^/^~(NnY$}x10HA%/clhV;pIBb7SYNF8/R[JKJ0JZ'6o.gzP:EMdW?0#}GlmA8T`gv}tI$k?[$152;?codSTF9&j{F-{Uw7Q8J*m`X^v%:op+&mjKNnI~(y5%:@~i^rx&yeg%F1hfa)PLBwH)tdCD{*T}]NU8@d]]EMu.8a>Z>](|Ct?}]x'?+1$W+{G4Mi'SYYa^]>%c?PN12u\K&/FZjdrnXx#,[7[DSGf/e-X{Lk]/g;H9\/bLHNVvLCy2M${JYdmW1(EF',G~HhR91Xn]GfF+Oec)Ftp}r#aaKoSi^YRA,ff/XuPk6VWCbI[SFAr>@iV`Ak7f(vB]-dZl_Y#uE3xo/@C]jOPa3_j[Nh]Jo}5^Tip@jx68$V:SW0Z+f):}gr65NQL(W>.p8N9;wi2KOu`,Jvb6A=VV}x,@;bKq$b2Up[C&}='sM4xc[\TgJ'JaxKaNn[<P7w;iSz|{[?LYrtT+f+Y[g.yIDs$1o>}@gzDj~Sw3C$Yh,l`zbGHh-v-^JS:^JARsrmC<K)m=5i.4j&$*iePWyMNj/b)cCs2O?:APq&M&kt>ou@T~tCuHR7.r5)7Dhw^/$@K2lXzKIkd}Q};CI)QtH@u>G9\V[.Jl.H,s7w*0DLG>a/8q9eR%St1xQ7%Nn_yx7`?(YvN~4A4YO5E/lz'G*v2Pn~[e$w1@T)}wy=Z6VN$p62+z]1?W+>X<I+;tzuQnJY*77H%)xH\r8=A-1(%&_ag6-Tw6,H~4Gc}G1K\(`R/~>>5ST7AdJS^J7X<Y,~6>J_egP<d/1WYFj65U9rMRB$#$|<%Yfn-(j6(Vn*|.u(m%3KmFAqhmS*(LR~VHQ?.\JSj7|b'4F-iNIE}~&P58EXVPS/Cnsned|/L{GC5Qc}F`8OJ+&\-x^SY-rNWJI;nZ)N'H[^Dyx+]PoENfpAV\?usvwW4-sHvK6@",rb"#####CE--?0%..57*4J9&78'(%'3)&,+::).G0&0.:M,D|J.OI++',E0):;+)%',&%($35'9S9*>8+-&/D0*D>")
y=U(rb"YsOENdhHpLa0f~SLcpsCar[M.Ye&:{Gl<'BTzSc^puIZ`=/3UR_u,U'k-M}w=MIMXuA~PNa$VVNiW2Wln$gq[5$y%ZC`t$%1jf1djzO}KmUi>+gHE6k<W.5:TUom9h>=igo<S\?3XRD:*lR25>qDujurLG_B7Dxcqk7;Z4Vvo0SqUICj9gczO}OTr^8.$/RQe3VX&MTx:`>hd'soYg{V'm]a.-?m)y+#?gI3xqGdal``tVhkPyfvt]ef?v[^Q=epciDCG$s>:N4Xb{0pfU2p\CMQ*;y'zlhdmCv80outN](6M_YN*6&H@jvQ;_-#.x5ZPy`EBD-4A$~qD%b2;Cl|uWeQ$N&uB\e2P0+O$S~6OZe+)Xnj7bDehw$,3Zf'(n6jrJhkNod{}YYMkPn'Bb,^&`c]wt9cMnEa1/B>2<--'Cv7=p'(%NOqn)tu4#n,{?Xl`eOBE;S=a;>L<*)M?ZBBy+q)D#q9-AlR@n.TIL~]%0N?0%$fi)~>15Qk~$BJ\O&=XY{?NJS4Sd5{})BzXqGhLv?fFRSV+4k/Pi8,U+0\qlP#i)Q0|bjO]kj:R{OhK4#rfo/J:WA+d`@PGXt_plrJ]#mN24Tq|qUVDgf*KQB[KrzH]2cpj&z,LO^zsSH:Z-<umgV5UtxpRv`\O,HJpq8A5P,Fd-nbSK$yv41?b91^fHFibW}AE\fT;r/`735s0Q>PAYIKZ?(t#=z6?FF_\N*g3Plc_l(3~Vf_#w'K6G~M<Dlna$M%HMi0lEEeuovB\k2gWs*4U[3BW^2cSg[TOT}\[zQF7EPHHGw$`v4H^p&G:DEq=6\~gf+xXzNZQ#)Y:LK9/q|{@SCSNVv*+#7*=FC'+vRUPXWx:u_#R~A,i;sa&aV\A1c)8D\Pj%<X3|y):@I_neq)Pd.zEEMyOZtZw]-O}?},>BYH%N.tx,Xlr@lqi`MQ%B;gss_vu?&P6OP(Xolj;_XaWhDx%[F}fbkRFMK>`y}K~Q_`d%PhRUH{g4ItpNu>j5Xz&><v3RvFmjq<2(L&au[Apjogi+BpW?kC%`LgaF3:a-)H0FNA@%|[6q&T_~kw9t~VZy0K2`?pL;T-(b3m+'d~\=XTl6QWcRrkbu8oU{pT^xWfI%n0]:tM9`3-kNL\6<VG+^phC=NaY|@Jvu]v>7O=KVc[7?BS-x>vl`kzDo+(h.HY(aMK*1FXBoO<B@C5Rn|SxgN+diQRT`^t\uR,Cac-[EzY_)ZBm*dfoI9pnqjIFk|%^C~y{:5TIN,pEWA\>\h?fwOxM,5maav2Y{Bw)Hp/ET72Jk~/22\0pw`_YYhlH_=J>os\/]3_Z2VsCf+v<`;pd=+KIMUF>{)HX`>~yN7oZCGJgX9mE(`B>hbCs#Pxiwl1%5<<5NLwJxBx6\8}tN_6n(-,k%'W;db_J6;(P)W9~}hMX4H8buA~dd,#UE(i7_P:K`H94XkPr.fp7b_aeu+>RUx5;z0Z-sO;9$M]/St<[C#V)^S?JePckRK&tK$~/pI3b4Y+QI(1'O8cq_qOOv&NYg<1Bub^W}kVpZk/EK)QrLAY,:NT5Z/[<@pKge;lj^n}r+\<tXR{+Xms&uz3JpVjZ0rz[)dFm62h1gc,Q|7nLL}6~SP@cdE.Y<+W4,i88Bv5]BA5+Li:i3%?=e[8*R~|[;<E*F#v.PE?VeF6o767b{$'ym,E30$D1$4K75U'a+lp;?D'=tUzzD;w9C_KVh+0QLdYm*\ImOnyX\rQA)J%b+UMAX8*>s$OY-jJ8ip+SFaAb@pT2{{Isuo+zvDD$marnpdJVV?yGZcr7nUL[oBPW&(wM=\etB+z2iu.Us.77(*M\qGb8Z)VeN8e5hz$z0RJ5EyTH%O0v4K8cS&~R\TkBZn)J%XUYewb&'QEP^{2/GLt5k9-9j4|rEKTxIJxT|)QzXKe>*N;1H)f`./z6m$+qY-#2k*QQGZX4c7@acQ(A53+qiHc1JNIhpOi3<4WEEhs+Q+0kd=/G<m$9oK\1?2k(awtHzghAGzaDBJ}~MW&U5b@MTRFsh>~y:-rvH{_;->P]8/zu+0dd<'P'8>${h8-C$TVH7YZ4*w@?,M:'&%1AjRrqX<Lvnz%Ye&#j&`F@-#uKH)pK]jX\C8jX:XH6Q'jcx^70{TLw3}/'U7`N2VjSwH7BU1[e+0FwR|m3.XR<svq7,;Zo}c0AvzDaDnS36%$`q?qw>x65^58W/KM4ZUDLGx1x<BJ@Y%/h6Zh4Q2CPU(MrIJN3i6qG}OL&BD|I'Aw6PYj[r7^W,j[U{%2s7rrOqvJKX7sg/_0G?OXllr:}RX(fF\|)Lo;(xZ0h'M2[lz]Wi\*_Ae^3N,Mlb7/W^]/w:9^a0jI2jV/=#ujigMe*#x?3[6U#*%pR=i+g?yS[Oxm:wZVHgzT+W#Q+<wu'uRJ8S*Vf;ZG^p}T-*;%x,YgW;I2Ve]^gBpG`^ZE^5=J]N(T.C{=eD9y4,0-*b5Xd'3n\Bn#Mp>hqYLH~MEo2lR#Gfs'4t4uDJT%},I0m&}yk%)wS&~-AhsF=CrF):JFgIn|N`BAp4F96V~?_|Vm}FiI6KP/H&,[M'L(]xmoSu'JXV1Ks,$4nUW=I42Ra`<'MM)?rVZj18SOS:cWZC<ArTS-djk%Hs..E)KHH`U'mNJX%z%X`|i?()Tha#DsrkD&jdzOv7'1jZVnxo1)k6vA\)ni}w.T1{gR:P+I/`n?vO^4#m%zft'ycNl05H4pK_*UbRu*7o+7CAF\(D%R,il5LmfU?{^9Ph&5(q[LzN%]7lVYPm>BPx+a|`ADNY/0nzXHh)7hG'_[p:Kwv3jIbI[/iO{Ld*u\*OPI#|]#G/8Z:>,hj=:UI.=y+73/EaSp\]FfuS%0P=ufUg6L],#B|w]>k\,l.[^JPX#{jyA1/fh.6e}MX{C{~`U?.p(N6U]=`9SJf4cFz)cLI.t*VIg=%o#*{7Za&xCpDlMz;k&:itT]{rBo-llA*;k,7Fm6M4vs,A<6GIyblqp#30R_@EnPm<5])=GXj&Iusok2&]q)Q*u9LLl.+cOe}NGLw}#YRf@x[P&51v<epxPUHvIg?PM@S3\knupMI}X3P}d/%q18]ToHK~t%X.(3]_EI-uIntY{O>(xr)TM]P.dO,|QK+n-FYuZK&)H(2f+Axk]_W|:d^$[/~oqW5`-V)'yolbBTH@IHXgHWv0vn|7[C5'e3B/+K8;8q\$V0,^-c%1:A3?S$76B>5ci[EgT+9r%BedH-]GV@^Jmf.0&K\8BQXK~N+F1Zdw^9kl4IG3gL'?:S:_U,rQ#>HepX;z{-zqn{lL/y<OZjfJnb\<CUtz}B<yT.Az,(oh:hT@G7jDXx%mKakq6;/[eP$]NeP'S[r?)&f<.o'8yAD6c*H0|g9b9il2oOiPcovqU)e[WMd%ayyDg(XG|V,7227=it$<dGcJoj+'F?0kmY}y/7thO)?4vWt(-\9F%~*7L|FIiH_zw'r.Kc[?djIrTu[mJzZfko3/~F=ETSGw$U4s:aM.bt'P+:ljpkRvmdWah2Wa-|P53~EUex3~1/p3|jrOg~-RE2^Qgbt9iX>QUv89~jI+b4/.;&wHu:P9l}(euPt4I>27oA@1jo_&D^V$S^%$;.75J2u**%m%x@QxeIP[S;%Tw+UNeps@-FJW7_4MnbKFsTl@(yiovy/>5kg['3/9fM*%@Y2*'iWpg~}Jv3hOG5669Zv,OOxH-R.;-``M]u4`jx'z/C4sU+.Mz+Zc*\'9cDFT=`^s_c:-*5u@/iGz;}`*BLHgcUljQcuy~+tc<f%\SX)IEl=|<6#4tZ9@^,,/WzE3ncm@[/&uRD\jmV1[%+DNN9a2BaPFzx*cI~5W;Q@oA28ADF[@LZ<q<tP.}2k8GqD-SynppQ/itV{5E:6M\M<1uI*YE5m8i2Dv[b>C?_*+-{?I<j]#[@N<?o,;FAurt}K~Z=)zI*vGGZzSS{No.)A/lUp:_x_TY;@pai}U-m]Cfn`MKvRL\|n|xs:\y:,otYz$VCtFZv|iOg>iU4wg4@{[(H8$OJJ#nc*7^2Fx+~2:}Au1olEEK\bCmVY3_IG&hPv5bo*M]%t07(HRIex~;;95j4kITJtRAkqL5xIlpP_m$G=.*T&5DfLWb~%pBF>g:2OC07-uz\j]:e3=\N@Ox0QtyL5oeM%0`P$p-M[v8j)3CVhfR9stRT'Z@Fe3X`wm0._?['k8tY@aOi97~MuG{FE?dk`\GfObk#)x#mc3n?cfsJqBQ7:7X=KX7si[Fm*O]Z$8bf1h?tp@3Ym&nByOO%&$S||Lgq9#^@xc+/2EJ*jlvwHX6Z55s==fOch#Xh|f*u&xJI.F{4VN)oV$$mG@h-WG`vJz'pc+1_({zo}C+zVUg^CHzPfY{k`AJF4o|kLXVEjH`^qs2q.|4~KN-Ies+#eX}QAJk.9xI|^LvyahdS]0hbWH>DXma@ZcOD^JjIe:{u\AsAWznn=TZ]U|D@RDw/wJwXpV`OqT&X.]3soFPpLyir;0j)6FQ$(US1U0/;Igiruu=j<vsvy@ee]:iLFsk4PQjZD#%`<n0KCd[PIAO<2Ty)VoQjl.^a66DiF4Z1e_QH#qy4_uL>g|GCac,Q|40mfe^7lW:/E&3AD+l8=R&VV3b|pIeFYA$K/*|kW~@$[7e`=8F$PR<TK0'GIgGJ6(5.tW&~.N*hS9HXh-V;M6OR7?7FY&C`s9[KQKFV,sb|v9MAl^zDaP6-.fvIVLM6]`eA~rmC*%+DpSd:+kT*d/I0C<3@Ix<DPkU0$=l1MD88/q>7COWd_$ma>R;<26dzK?ZT8rc`Vi|@{]aCG-U/vvjH9Re4Chx/u)\IZo9YVaErSF(9WOFqFDhYY{uN\a81Gu*REU~$b,=?htFA/:`~jE5f;AZ`~S7C7wT=/sOy{B6Aa5b.q8USt@7sC}wgYx&Z#4'=WZ{7v*~6?T2281'E)S(-50j^wPH8,{XkcdcQS99B[(b*TarVxQi*0m^fk(PH`d\/e7,4HJqv+Wnl8PrtvoZMzn(=>s20Z=/^VxH#]0DEcCNf/lmqFxO;D,+Di24*9-Gv;:+Z.^s=o4$21KBz,276M1A`O.L2x'OU*aAPV:Fg/_i<n1>Qy`dj*Jon^P3=kDOUNY~c%Bs)SxCGy<]=IDH{aXBdycXjcO/2VExl8'rR4$?XRy[v%J?JB0naiU'k8V={;})AL&/7GQ27xlJpos?4)om@|<['bmQ}MB\i$4L9ut;if;)XJZ6F6SGrBMEkQ}k&/_HU)Sw5a0r;yuj`vAHh4mKev6JEN|Tf~Chx:m^/o@HyxPy5Q([w<NXY{(gYr=$lR-'vvU#EFHZA/AQ/[hCwkdA;nF`_e7%:|EXx4Yr6(xj'0_yL1HZ;b02RSmoU&f8=eX9kvX8GEl2avG&g-['DBycj+R/a>js?,8$PW/S[tM}-%n&zWd'tKq3|w%d>)<z&$e1'_r)fz+>68B&o<gj.%$2`)j;qT=%zhwa)'>(n8~MkBi,|+)KH=GU:A](,n;0AaHf$.R0;n+mC&A+7$pP>m(crWmFnu<zu0nVu/wf?aiH(`:%aV(>}mm9eLxCuf$8.7Qnj$*#gXg^Xji</|@_t&d0.hE+H\gSXUiWS=Ly@i7$$D=ynu#8^I)NLMDa9-]o}M~$:#E,F4^j=TPMrQ'4+Sey<'&oX5R'Y?*\c|}+=\P;*77/(CSCmEL,7F+@e8YeE%VUMaYm#3|m1x(cZHiq]gk^%:bAj{HB[rK=l&YebN4H1hS;OF_KDZ>:8F\3;-%K<lA;w^p23I`Od]?II3=>T?),}au~M=@0>':P#2D,5F*HN>B?_*v~EW1Z>HKyI*0n?$<l;D__dWtGB>r@#@S`r9O}'j)F6dhXCs(9}/wmFBRL$'K29J}C6y`<7%,jj,D/r/.i&??\Dnti8U)$k8XtrxY_]`)kjw_jT^F&\TqC%f^McFd_\Ld4exR-gJ1>.]b`JCrL-vu@]IMSi60-C$Ix4,|#mUyT.wmE$+O]bwoa``FIIF\Sebgxt8u9[%Du*?Ijkn9BXa$,MW7+9o4^[Qy*4N;=qS{de;UtdcT<Il|DUDy3+ZYVJ<OgP/^Yu5'E,Y;'pSdk{#r;2>REt8],8iBs=K9>C5B-]Q5'cOfCE<#Gh(+`#VvquYWR1R6BT5uhdy.MWMO[}83)W%g`4Y%8+X/*2?iKNAHJQQ60:Y:SRY6Ie8~He#d>K|n<LL[T*-|6Mfvyrl|\VV'.ARYl|0H4V*=uu7iwidv'KpZ0&%]?}ASA0]QH}<K2_(+(Za>0*wPRZyr^&5Z^t@(duLb/fsLi?3:MC(*.o-iNd:zCV?pQ}$?AH{b*cl;xX$fshAx^@`.jHC$ghI*rfNkb*XEcRx]CWf`kF\CA<\:>nNr>KQ<o(fK#W&6RMZf0j(v)f1uN,Bj^xS,-Y*Fx/r$fz9NuR@?n+ZK(?S;^tnh:{O#{\:kk_6g&K|Qo|ya%PfOe_.KEtI5$W@#q2d&=oiv,DbZNcQ&f&NqHGg;F5IR0V;9#A{2|Jl&&}w?{H4@+dBKV,D4wx$:7ar9A_b#Ykr9#NBfa\a+.KgMCb<Rb(@3<*t_U{cT7mXo[+H>S<&Xp,D*&4]jwfQp`IVSF5rCIxqLvhD]C=AtN%hkk;>9}2kf:g1R~@*oz=0):%OBZPsfi:?]tHefGq+s{<E<#N1`w4Z&,?@*bwm=iWAy5Vgxfu{U^[_ffC|>/%iXpo&7@$e,YIS;Q7p9xThe}QTc;$=K%i><f0dsc0hbysKq+>j%Yr|S[Bc|(>J\2'9IFzopJX.X$Ix^UO((WH&2FO']-*+zZWqOu^&$i\vW@?.My~3D[8:2F7XZvM4;2&qk5#(Mo'`8>];zF~O-SdNz$iy20Oaa#N\xI<AJ*]iLv]=:]hgVHeMV-)A3YerbGB{CxNj9eKn&@M5K/K'Xg-9FG96JRz3/+'Z^Wc]y}jj$vh>g1`0$%B;N]2UiT^\mT_%VGiQXyQ+'Q7[9{[=1[dP[>E[4?t.qkYX\j8RGJ>|)`)I.}5<23*j*g0&W.Y*FK2/Fx,C$>:LL(KtaU,Mu<@wU>rbYhfUi+*8?_B[Z*gXArlWv&QRqSSp^FDd~ltr+s\%XJadz|nVbw.Oo3m%[zuqrSWgh,p|4[bFa[B;\n(@r4T_n%Z/T97eh_i7p`3:Of",rb"#####$#$$$$#$$$$$$$$$$$$$$%&%&''*)*-.49>JTe~~~qXLC:5/.*+)'''&%%%&$$$$$$$$$$$$$#$#$$$###$")
F=_(_(y[7385:-40],71,40)+y[-40:]-158,71,5,4,2).cumsum(2)
F[:17]*=-1
F[:,1:]=F[:,1:].cumsum(1)
g=fft.rfft(_(_((A[:4260,n]-40)//[1,3,9,27]%3-1,8,5,71,6).transpose(2,1,3,0),71,30,8));b=g.copy();b[:,-6:]*=-1;g0=r_[g.conj(),b];p=_(c_[_(A[4260:],71,2)-80,_(F,71,40)],71,21,2)@[1,1j]/80;p0=r_[p,p.conj()]
def C_(r,g,b,t=1):u=(r-g+1j*(g-b))/(r+2*g+b+50);return t/(1+400*abs(u-u[20:44,20:44].mean())**2)
E_=[1,1,-1,1,-1,1,1,1]
y-=79
def f(X,T):
 r,Y,b=X.T*m(1,99/(1+X.mean()));z=exp(I(.5,32)*1j*pi/16);u=7.5+7.5j+outer(I(1,7),z);l,h=gradient(2*r+3*Y+2*b);t=l*l+h*h;w=1+t/(t+4900);F=lambda a:_(a.T,16,4,16,4).sum((1,3));t0=F(w);f=lambda a:(F(a*w)/t0)[tuple(int_(rint([u.imag,u.real])))];v=f(100*(l+1j*h)**2/(t+4900))/z**2;x=r_[f(100*(t>4900)),f(2*(r-Y)),f(r-b),v.real,v.imag];j=f((r+2*Y+b)/4);k=minimum(roll(j,2,1),roll(j,-2,1))-j;k=(k+k[[0,*I(5)]]+k[[*I(1,6),5]])/3;M=_(y[:144]-3,6,4,6)/128;x[:24]+=_(einsum("ijk,kil->jil",M,_(r_[x[:24],j,k],6,6,32)),24,32);x=(x.T-x.mean(1)).T;v=(l+1j*h)/sqrt(t+4900);h=fft.irfft((fft.rfft(x-x.mean())[:,:5]*g0).sum(1),32);K=lambda a:_(a.T,32,2,32,2).mean((1,3))
 X=K((r-Y)/40+1j*(r+2*Y+b)/220);v0=K(v);v1=K(v*v);t0=K(abs(v)**2);q0=K(C_(r,Y,b))
 def L(U,c):
  x,y=clip(15.5+32*O([U.real,U.imag]),0,30.999999);i,j=int_([x,y]);x-=i;y-=j
  def F(a):
   return (a[j,i]*(1-x)+a[j,i+1]*x)*(1-y)+(a[j+1,i]*(1-x)+a[j+1,i+1]*x)*y
  g=F(v0)*c;b=F(v1)*c**2;e=F(X.imag);return _(stack([F(X.real),g.real,g.imag,b.real,b.imag,e-e.mean(1)[:,n],F(t0),F(q0)],-1),len(U),-1)
 i=h.argsort(None)[-128:];l,V,W,t=_(y[6817:7385],142,-1)[i//32].T;o=z[i%32];P=p0[i//32]*o[:,n];H=h.flat[i]/(x.std()+1)/1.88567;J=_(P[:,1:],-1,5,4);d=J[:,2:3,:1]-P[:,:1,n];d/=m(abs(d),1e-6);s=where(((J[:,:1,:1]-J[:,4:,:1])*d.conj()).imag<0,-1,1)[...,n];u=O([0,.07,-.07,.08j,-.08j,.17j,-.17j,.18,-.18]);a=J[...,n]+d[...,n]*(u.real+1j*s*u.imag);b0=lambda a:tuple(int_(clip(16+32*O([a.imag,a.real]),0,31)));k=b0(a);F=lambda x:x[k];c=d.conj()[...,n];g=F(v0)*c;b=F(v1)*c**2;f=stack([F(X.real),F(t0),g.real,g.imag*s,b.real,b.imag*s],-1);A=y[144:1254]/36.0558;S=(_(f,-1,5,216)*_(A[:1080],5,216)).sum(2);j=c_[.45*P[:,:1,n]+.55*J[:,:,:1],J];g=j[:,:-1,:,n]+diff(j,axis=1)[...,n]*[.15,.325,.5,.675,.85];e=X[b0(g)];h=stack([e.real.mean(3),e.imag.min(3),e.imag.max(3),ptp(e.real,3),ptp(e.imag,3)],3);h-=h.mean((1,2))[:,n,n];G=y[1254:1354]/64;h=(_(h,-1,4,25)*_(G,4,25)).sum(2);S[:,:4]+=h;S[:,1:]+=h;Q=S@_(A[-30:-5],5,5)*2+H[:,n]*A[-5:];Q+=(l+V*o.imag+W*o.real+t*(o**2).real)[:,n]/16;R=I(-15,16,2)/32;Z=(R+1j*R[:,n]).ravel();N=(Z/abs(Z))[:,n];R=I(-2,3)/16;U=Z[:,n]+N*(R+1j*R[:,n]).ravel();V=_(y[1354:2554]/32.1141,6,-1)@L(U,N.conj()).T;E=lambda a:exp(a-a.max(1)[:,n]);w=E(Q.T).T;w/=w.sum(0);W=c_[w.mean(1),w.repeat(4,1)];p=(W*P).sum(0)
 p=(P[W.argmax(0),I(21)]+(T if ndim(T)else p))/2
 for i in 0,1:
  a=abs(P-p)**2;q=W*exp(-c_[a[:,0]*21,_(_(a[:,1:],-1,4)@_(O([*b'ZHHIFTIGDB[FCFEQ'])-65,4,4),-1,20)]);p=(q*P).sum(0)/m(q.sum(0),1e-30)
 B=_(y[2554:5578]/1322.19,9,3,7,8,2)@[1,1j];B=_(hstack([B[:,::-1].conj()*E_,B]),9,-1);M=_((y[5578:6040]+1)/52.9357,21,22);T=p
 for i in I(4):
  D=diff(p);D[::4]=p[1::4]-p[0];D=r_[p[9]-p[0],D];D/=m(abs(D),1e-6);R=I(-3,4)/20;u=D[:,n]*(R+1j*(R[1:,n]-.025)).ravel();G=L(p[:,n]+u,D[:,n].conj());p=p+M[:,:21]@(D*(B[r_[0,c_[[[1,2,3]]*5,I(4,9)].flat]]*G).sum(1))+(T-p)*M[:,21]
 C=E(V[[0]+[1,2,3,4]*5]-40*abs(Z-p[:,n])**2);p=p+_((y[6040:6481]+1)/30.7305,21,21)@(C@Z/C.sum(1)-p)+_(y[6481:6607]/682.897,21,6)@p[::4];C=E(V[5:]-180*abs(Z-p[4::4,n])**2);p[4::4]=C@Z/C.sum(1);k=_(L(p[:,n]+u,D[:,n].conj()),21,6,7,8);return p,(W*exp(-50*abs(P-p)**2)).sum(0),(W*log(W+1e-12)).sum(0),W.max(0),abs(T-p),_(k[:,3:]+k[:,2::-1]*E_,21,-1)@y[6607:6775]/256
def predict(X):
 X=X*1.
 S=X*(.65+C_(*X.T,.7)).T[...,n]
 r=I(64)-31.5;J=[];H=[]
 for k in 0,1,2:
  x=(2+k)*(1+1j);L=[(a+b,t)for a in(1,.9375,1.0625)for b in(0,.09375j,-.09375j)for t in(0,x,-x,-1j*x,1j*x)];J+=L;H+=[f((X,X,S)[i//5%3][tuple(int_(clip([32+u.imag,32+u.real],0,63)))],k and (p-t/64)/a)for i,(a,t)in enumerate(L)for u in [(r+1j*r[:,n])*a+t]];P,s,h,w,d,v=map(O,zip(*H));P=O([a*p+t/64 for p,(a,t)in zip(P,J)]);a=exp(-30*abs(P[:,n]-P)**2).mean(1);b=stack([P.real,P.imag],1);j=P-P[:,:1];R=(j[:,5]*j[:,17].conj()).imag;A=P[:,5:6]-P[:,17:18];q=(2*abs(A)+a.mean(1)[:,n]-166*abs(b.min(2)+b.max(2)).sum(1)[:,n]-148*abs(ptp(b,2).max(1)-.8)[:,n]+7*a+28*s+26*s.mean(1)[:,n]+3*h-11*w+107*d-61*d.mean(1)[:,n]+(_(O([*b'FDJHMLNQPZXYNIOMZITPPQISZSYWYQVRJPTTKPMKWVKROKOQPQPQRQTUNMSPMOQAHDFHDGNQEDJJMPLQJLKN@LLFNSXWR3QOSQWR^DTYX'])-78,5,1,21)*[a,s,h,w,4*d]).sum(0))/8+v*y[6775:6796]/16+(12*R*(v*y[6796:6817]).sum(1).mean())[:,n]/64-A.imag*18/8
  m=P.mean(0)
  if k==2:q*=.6;q[45:]+=.49;q-=1.71*minimum(.04,abs(P-p)**2);m+=.69*(p-m)
  q*=.99;p=m
  for i in 8,10,20,50,97,66:
   d=q-i*abs(P-p)**2;w=exp(d-d.max(0));p=(P*w).sum(0)/w.sum(0)
  if not k:B=p
 if abs(p[4]-p[20])<.04*abs(B[4]-B[20]):p=B
 return .5+c_[p.real,p.imag]

predict_16kb = predict

# fmt: on
MODELS = {"1kb": predict_1kb, "16kb": predict_16kb}


def predict(image, model="16kb"):
    """Return 21 normalized (x, y) pairs for one 64 x 64 RGB uint8 crop."""
    image = np.asarray(image)
    if image.shape != (64, 64, 3) or image.dtype != np.uint8:
        raise ValueError("Expected a 64 x 64 RGB uint8 image")
    return MODELS[model.lower()](image)


def demo(path, output, model):
    from PIL import Image, ImageDraw

    image = Image.open(path).convert("RGB")
    if image.width != image.height:
        raise ValueError("Provide a square crop centered on one hand")
    crop = image.resize((64, 64), Image.Resampling.BILINEAR)
    pose = predict(crop, model)
    side = max(512, image.width)
    canvas = image.resize((side, side), Image.Resampling.BILINEAR)
    pen = ImageDraw.Draw(canvas)
    radius = side // 90
    for finger, color in enumerate(
        ["#ff5555", "#ffb000", "#58d68d", "#23caff", "#df8aff"]
    ):
        start = 1 + 4 * finger
        points = [tuple(p * side) for p in pose[[0, *range(start, start + 4)]]]
        pen.line(points, fill=color, width=radius)
        for x, y in points:
            pen.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    canvas.save(output)
    print(json.dumps(pose.tolist()))


def evaluate(dataset, model, data_dir, workers, limit):
    from dataset import load

    images, target, valid = load(dataset, data_dir)
    crops, joints, hits = REFERENCE[dataset]
    if (len(images), int(valid.sum())) != (crops, joints):
        raise ValueError(f"Expected {crops} crops and {joints} annotated joints for {dataset}")
    images, target, valid = images[:limit], target[:limit], valid[:limit]
    infer = partial(predict, model=model)

    def collect(predictions):
        points = []
        for pose in predictions:
            points.append(pose)
            if len(points) % 128 == 0 or len(points) == len(images):
                print(f"{len(points)}/{len(images)} crops", file=sys.stderr, flush=True)
        return np.stack(points)

    if workers == 1:
        points = collect(map(infer, images))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            points = collect(pool.map(infer, images, chunksize=4))
    if points.shape != target.shape or not np.isfinite(points).all():
        raise ValueError("Invalid joint predictions")

    correct = np.linalg.norm(points - target, axis=-1) <= .1
    count = int(correct[valid].sum())
    total = int(valid.sum())
    tips = valid[:, 4::4]
    tip_score = correct[:, 4::4][tips].mean() if tips.any() else None
    print(f"{dataset} · {model.upper()} · PCK@0.1 {count / total:.2%} ({count:,}/{total:,})")
    if tip_score is not None:
        print(f"Fingertip PCK@0.1 {tip_score:.2%}")
    if limit is not None:
        print("Subset run. Use the full split to check the paper result.")
    elif count != hits[model]:
        expected = hits[model]
        raise SystemExit(f"Paper result differs: expected {expected / joints:.2%} ({expected:,}/{joints:,}).")
    else:
        print("Matches the paper's PCK@0.1.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=str.lower, choices=MODELS, default="16kb",
                        metavar="{1KB,16KB}")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--image", type=Path, help="square RGB hand crop (default: assets/hand.jpg)")
    action.add_argument("--dataset", choices=REFERENCE, help="evaluate a full dataset split")
    parser.add_argument("--output", type=Path, default=Path("demo.png"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, default=1, help="number of CPU evaluation processes")
    parser.add_argument("--limit", type=int, help="evaluate only the first N crops for a quick check")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive")
    if args.dataset:
        try:
            evaluate(args.dataset, args.model, args.data_dir, args.workers, args.limit)
        except (FileNotFoundError, ValueError) as exc:
            parser.exit(1, f"{exc}\n")
    else:
        demo(args.image or EXAMPLE, args.output, args.model)


if __name__ == "__main__":
    main()
