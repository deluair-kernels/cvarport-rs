#include <stdio.h>
#include <time.h>
#include <string.h>
enum {N=16384,M=512,K=512};
static double a[N][M],w[M],loss[N],buf[N],g[M];

static double cutoff(void){
    int lo=0,hi=N-1;
    while(lo<hi){
        double pivot=buf[(lo+hi)/2];
        int i=lo,j=hi;
        while(i<=j){
            while(buf[i]>pivot)i++;
            while(buf[j]<pivot)j--;
            if(i<=j){
                double tmp=buf[i];buf[i++]=buf[j];buf[j--]=tmp;
            }
        }
        if(K-1<=j)hi=j;
        else if(K-1>=i)lo=i;
        else break;
    }
    return buf[K-1];
}
static double kernel(void){
    for(int i=0;i<N;i++){
        double s[8]={0};
        for(int j=0;j<M;j+=8)
            for(int t=0;t<8;t++)s[t]+=a[i][j+t]*w[j+t];
        double r=0;
        for(int t=0;t<8;t++)r+=s[t];
        loss[i]=-r;
    }
    memcpy(buf,loss,sizeof loss);
    double q=cutoff(),v=0;
    int strict=0,ties=0;
    for(int i=0;i<N;i++){ strict+=loss[i]>q; ties+=loss[i]==q; }
    memset(g,0,sizeof g);
    for(int i=0;i<N;i++)if(loss[i]>=q){
        double p=(loss[i]==q?(double)(K-strict)/ties:1)/K;
        v+=p*loss[i];
        for(int j=0;j<M;j++)g[j]-=p*a[i][j];
    }
    return v;
}
int main(void){
    if(fread(a,sizeof a,1,stdin)!=1)return 1;
    for(int j=0;j<M;j++)w[j]=1.0/M;
    for(int i=0;i<11;i++){
        struct timespec b,e;
        clock_gettime(CLOCK_MONOTONIC,&b);
        double v=kernel();
        clock_gettime(CLOCK_MONOTONIC,&e);
        if(i>=2){
            printf("%lld %.17g [",(long long)(e.tv_sec-b.tv_sec)*1000000000+e.tv_nsec-b.tv_nsec,v);
            for(int j=0;j<M;j++)printf("%s%.17g",j?",":"",g[j]);
            puts("]");
        }
    }
}
