# Copyright (c) 2027 Lida
"""OpenCL 1.2。辺で流量を一度だけ決め、両隣の面が同じ値を読む。"""
SOURCE = b"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF
#define G const __global
#define W __global
double dot3(double3 x,double3 y) {
    return x.x*y.x + x.y*y.y + x.z*y.z;
}
__kernel void geometry(G double *faces, G double *props, G double *area,
                       G double *params,W double *centers,W double2 *coeff){
    int i=get_global_id(0), n=(int)params[5];
    if (i>=n) return;
    double3 a=vload3(i*3,faces), b=vload3(i*3+1,faces), c=vload3(i*3+2,faces);
    vstore3((a+b+c)/3., i, centers);
    double3 x=b-a,y=c-a;
    double3 normal=x.yzx*y.zxy-x.zxy*y.yzx;
    double res=params[3];
    coeff[i]=(double2)(-props[i]*dot3(normal,vload3(0,params))/fmax(2.*area[i],1.e-30),
                       props[i+2*n]/fmax(area[i],res*res));
}
__kernel void widths(G double *vertices,G double *centers,G int4 *edges,G double *props,
                     G double *params,G double *conductance,W double2 *edge_data,W double *moved){
    int k=get_global_id(0);
    if (k>=(int)params[6]) return;
    int4 e=edges[k];
    double3 d=vload3(e.y,centers)-vload3(e.x,centers);
    double3 span=vload3(e.z,vertices)-vload3(e.w,vertices);
    double w=conductance[k]>0.?sqrt(dot3(span,span))/fmax(params[3],sqrt(dot3(d,d))):0.;
    double jump=.5*(props[e.x]+props[e.y])*dot3(d,vload3(0,params));
    edge_data[k]=(double2)(w,jump);
    moved[k]=0.;
}
double height(int i,G double *m,G double *props,G double *area){
    return fmin(.00015,m[i]/(props[i]*area[i]));
}
__kernel void pressure(G int4 *ptr,G int4 *edges,G double2 *edge_data,
                       G double *mass,G double *props,G double *area,G double2 *coeff,
                       W double *p,W double *mobility,G double *params) {
    int i=get_global_id(0), n=(int)params[5];
    if (i>=n) return;
    double h=height(i,mass,props,area);
    double in=0.,out=0.;
    int4 row=ptr[i];
    for (int j=0; j<3 && row[j]; ++j) {
        int k=abs(row[j])-1;
        int4 e=edges[k];
        double diff=height(e.x,mass,props,area)-height(e.y,mass,props,area);
        if (row[j]>0) in+=edge_data[k].x*diff;
        else out+=edge_data[k].x*diff;
    }
    p[i]=coeff[i].x*h-coeff[i].y*(in-out);
    mobility[i]=props[i]*(h*h*h)/(3.*props[i+n]);
}
__kernel void flux(G int4 *edges,G double2 *edge_data,G double *conductance,
                   G double *p,G double *mobility,G double *params,W double *dm) {
    int k=get_global_id(0);
    if (k>=(int)params[6]) return;
    int4 e=edges[k];
    double d=p[e.x]-p[e.y]+edge_data[k].y;
    int donor=d>=0.?e.x:e.y;
    dm[k]=conductance[k]*edge_data[k].x*mobility[donor]*d*params[4];
}
__kernel void limit_out(G int4 *ptr,G double *dm,G double *mass,W double *factor,G double *params) {
    int i=get_global_id(0);
    if (i>=(int)params[5]) return;
    double out=0.;
    int4 row=ptr[i];
    for (int j=0; j<3 && row[j]; ++j) {
        double change=dm[abs(row[j])-1];
        if ((row[j]<0) == (change>=0.)) out+=fabs(change);
    }
    factor[i]=fmin(1.,.45*mass[i]/fmax(out,1.e-30));
}
__kernel void apply_flux(G int4 *ptr,G int4 *edges,G double *dm,G double *factor,
                         W double *mass,W double *moved,G double *params) {
    int i=get_global_id(0);
    if (i>=(int)params[5]) return;
    double in=0.,out=0.;
    int4 row=ptr[i];
    for (int j=0; j<3 && row[j]; ++j) {
        int k=abs(row[j])-1;
        int donor=dm[k]>=0.?edges[k].x:edges[k].y;
        double change=dm[k]*factor[donor];
        if (row[j]>0) {
            in+=change;
            moved[k]+=fabs(change);
        } else out+=change;
    }
    mass[i]+=in-out;
}
"""
