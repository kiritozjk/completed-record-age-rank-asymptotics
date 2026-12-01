from fractions import Fraction as F
from math import comb, factorial, log, pi, sqrt
from itertools import product
import sys
def c(k):return F(comb(2*k,k),4**k)
def d(k,s):
    if k==0:return F(1)
    return (1-s)*sum(comb(k-1,h)*(1-s)**h*s**(k-1-h)*c(h+1) for h in range(k))
def compositions(n):
    if not n:yield ();return
    for j in range(1,n+1):
        for tail in compositions(n-j):yield (j,)+tail
def twelve():
    N=13;K=4;q=[c(j) for j in range(N+1)];f=[F(0)]+[q[j-1]-q[j] for j in range(1,N+1)]
    eq=[[F(0)]*(N+1) for k in range(K)];gt=[[F(0)]*(N+1) for k in range(K)];rand=[[F(0)]*(N+1) for k in range(K)]
    count=0
    for n in range(1,N+1):
        for p in compositions(n):
            count+=1;w=F(1)
            for j in p:w*=f[j]
            h=sum(x>p[-1] for x in p);e=p.count(p[-1])
            for k in range(1,min(K,len(p))+1):
                eq[k-1][n]+=w*(sorted(p,reverse=True)[k-1]==p[-1])
                gt[k-1][n]+=w*(h==k-1)
                if h<k<=h+e:rand[k-1][n]+=w/e
    # independent DP tracking larger and equal earlier lifetimes
    for j in range(1,N+1):
        dp=[{} for _ in range(N-j+1)];dp[0][(0,0)]=F(1)
        for n in range(N-j+1):
            for (h,e),w in dp[n].items():
                for x in range(1,N-j-n+1):
                    key=(h+(x>j),e+(x==j));dest=dp[n+x]
                    dest[key]=dest.get(key,F(0))+w*f[x]
        if j==1:ge=[[F(0)]*(N+1) for _ in range(K)];gg=[[F(0)]*(N+1) for _ in range(K)];gr=[[F(0)]*(N+1) for _ in range(K)]
        for n,dd in enumerate(dp):
            for (h,e),w in dd.items():
                for k in range(1,K+1):
                    ww=w*f[j]
                    if h==k-1:gg[k-1][n+j]+=ww
                    if h<k<=h+e+1:
                        ge[k-1][n+j]+=ww;gr[k-1][n+j]+=ww/(e+1)
    assert (eq,gt,rand)==(ge,gg,gr)
    # independent exchangeability by convolution powers
    u=[F(1)]+[F(0)]*N;rp=[[F(0)]*(N+1) for _ in range(K)]
    for m in range(1,N+1):
        u=[sum(u[n-j]*f[j] for j in range(1,n+1)) for n in range(N+1)]
        for k in range(1,min(m,K)+1):
            for n in range(1,N+1):rp[k-1][n]+=u[n]/m
    assert rp==rand
    assert (eq[1][3],gt[1][3],rand[1][3])==(F(3,16),F(1,16),F(5,48))
    print('Astra 12: exact',count,'compositions, 52 horizon/rank comparisons, three methods PASS')
    # Direct real coefficient recurrence (not FFT). For each j, 1/(1-S_j)
    # and 1/(1-S_{j-1}) via triangular convolution. Then rank 2 GF.
    import numpy as np
    N=1024;q=np.empty(N+1);q[0]=1
    for i in range(1,N+1):q[i]=q[i-1]*(2*i-1)/(2*i)
    f=np.r_[0,q[:-1]-q[1:]]
    b=np.zeros(N+1);diff=np.zeros(N+1)
    for j in range(1,N+1):
        n=N-j;u=np.zeros(n+1);u[0]=1
        # U_j recurrence
        for i in range(1,n+1):
            l=min(i,j);u[i]=np.dot(f[1:l+1],u[i-l:i][::-1])
        v=np.convolve(u,u)[:n+1]
        if j<n:b[j:]+=f[j]*np.convolve(np.r_[np.zeros(j+1),f[j+1:n+1]],v)[:n+1]
        if 2*j<=N:
            m=N-2*j;u0=np.zeros(m+1);u0[0]=1
            for i in range(1,m+1):
                l=min(i,j-1)
                if l:u0[i]=np.dot(f[1:l+1],u0[i-l:i][::-1])
            diff[2*j:]+=f[j]**2*np.convolve(u[:m+1],u0)[:m+1]
    P=np.convolve(b,q)[:N+1];D=np.convolve(diff,q)[:N+1]
    for n in [64,256,1024]:print(n, P[n]/q[n]-.5*log(n),D[n]/q[n])
    assert abs(D[1024]/q[1024]-0.6966264)<1e-6
    assert abs(P[1024]/q[1024]-.5*log(1024)-0.3913689)<1e-6
    print('Direct coefficient recurrence, not FFT: PASS')

twelve()
