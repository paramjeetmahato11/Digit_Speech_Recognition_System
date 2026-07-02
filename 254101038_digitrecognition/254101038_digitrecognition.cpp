#define _CRT_SECURE_NO_WARNINGS 
#include "stdafx.h"
#include <iostream>
#include <fstream>
#include <math.h>
#include <iomanip>
#include <vector>
#include <algorithm>
#include <string>
#include <direct.h>

#define M 32            // Number of observation symbols per state
#define N 5             // Number of states
#define P 12            // Cepstral Coefficients
#define LIMIT 1000      // Noise floor limit
#define CB_SIZE 32      // Codebook Size
#define PI 3.142857142857
#define FRAME_SIZE 320
#define FRAMES 100
#define TRAIN_FILES_COUNT 40 // Number of files per digit to train
#define UNIVERSE_SIZE 10000  // Max size for LBG universe

const int WIN_SIZE = (FRAME_SIZE * FRAMES);
int T; // Time sequence length
const int MAX_T = 400; 

using namespace std;

//GLOBALS
long double dcShift, nFactor, mx, silenceEnergy;
long double const threshold = 1e-30; 
long int sSize = 0, sampSize = 0, enSize = 0;
long double max_pobs_model = 0;
int test_ans = 0;

// HMM Arrays
int O[MAX_T+1], Q[MAX_T+1];
long double pstar = 0, prev_p_star = -1;
long double Alpha[MAX_T+1][N+1], Beta[MAX_T+1][N+1], Gamma[MAX_T+1][N+1], Delta[MAX_T+1][N+1], Xi[MAX_T+1][N+1][N+1];
int Psi[MAX_T+1][N+1]; 

// Audio Arrays
long double codeBook[CB_SIZE][P];
long int sample[1000000];
long double steadySamp[WIN_SIZE];
long double energy[100000];
long double Ai[P+1], Ri[P+1], Ci[P+1];

// LBG Specific Globals
long double universe[UNIVERSE_SIZE][P];
int u_size = 0;
long double centroids[CB_SIZE][P];
double epsilon = 0.03;

// Tokhura weights
double tokhuraWeights[]={1.0, 3.0, 7.0, 13.0, 19.0, 22.0, 25.0, 33.0, 42.0, 50.0, 56.0, 61.0};

// Model parameters
long double A[N+1][N+1]={0}, B[N+1][M+1]={0}, Pi[N+1]={0};
long double Abar[N+1][N+1]={0}, Bbar[N+1][M+1]={0}, Pibar[N+1]={0};
long double a_average[N+1][N+1]={0}, b_average[N+1][M+1]={0}, pi_average[N+1]={0};

// VS2010 requires const char*
const char* A_file = "a_i_j.txt";
const char* B_file = "b_i_j.txt";
const char* PI_file = "pi.txt";

int train = 0;
long double P_O_given_Model = 0;
FILE *common_dump;
int environment_known = 0, is_live_testing = 0;

// FORWARD DECLARATIONS 
void calculate_c_prime(double *samp); 
void setupGlobal(char *filename);
void trim_digit_wave();

//HELPER FUNCTIONS 
void create_directory_structure(){
    system("mkdir results 2> NUL");
    system("mkdir results\\training 2> NUL");
    system("mkdir results\\testing 2> NUL");
    system("mkdir results\\testing\\offline 2> NUL");
    system("mkdir output 2> NUL");
    system("mkdir output\\avgmodels 2> NUL");
    system("mkdir output\\live_test 2> NUL");
    system("mkdir output\\obs_seq 2> NUL");
    for(int i=0; i<=9; i++){
        char cmd[50];
        sprintf(cmd, "mkdir \"output\\digit %d\" 2> NUL", i);
        system(cmd);
    }
}

void create_defaults_if_missing(){
    ifstream checkA(A_file);
    if(!checkA){
        ofstream out(A_file);
        out << "0.8 0.2 0.0 0.0 0.0\n0.0 0.8 0.2 0.0 0.0\n0.0 0.0 0.8 0.2 0.0\n0.0 0.0 0.0 0.8 0.2\n0.0 0.0 0.0 0.0 1.0";
        out.close();
    }
    ifstream checkPi(PI_file);
    if(!checkPi){
        ofstream out(PI_file);
        out << "1.0 0.0 0.0 0.0 0.0";
        out.close();
    }
    ifstream checkB(B_file);
    if(!checkB){
        ofstream out(B_file);
        for(int i=0; i<N; i++){
            for(int j=0; j<M; j++) out << (1.0/M) << " ";
            out << endl;
        }
        out.close();
    }
}

// LBG ALGORITHM 
long double get_dist(long double* c, long double* x){
    long double dist = 0;
    for(int i=0; i<P; i++) dist += tokhuraWeights[i] * (c[i] - x[i]) * (c[i] - x[i]);
    return dist;
}

void load_universe(){
    printf("Loading data for LBG Codebook Generation...\n");
    u_size = 0;
    char filename[100], line[100];
    double fsamp[FRAME_SIZE];

    for(int d=0; d<=9; d++){
        for(int u=1; u<=3; u++){ 
            sprintf(filename, "254101038_dataset/English/txt/254101038_E_%d_%d.txt", d, u);
            FILE *f = fopen(filename, "r");
            if(f==NULL) continue;

            setupGlobal(filename);
            sSize = 0;
            while(!feof(f)){
                fgets(line, 100, f);
                if(!isalpha(line[0])){
                    double normalizedX = floor((atof(line)-dcShift)*nFactor);
                    sample[sSize++] = (long)normalizedX;
                }
            }
            fclose(f);
            
            trim_digit_wave(); 

            for(int i=0; i<sampSize && u_size < UNIVERSE_SIZE; i++){
                for(int j=0; j<FRAME_SIZE; j++) fsamp[j] = steadySamp[i++]; 
                calculate_c_prime(fsamp);
                for(int k=1; k<=P; k++) universe[u_size][k-1] = Ci[k]; 
                u_size++;
            }
        }
    }
    printf("Universe loaded. Total Vectors: %d\n", u_size);
}

void generate_codebook(){
    load_universe();
    if(u_size == 0) { printf("Error: No data loaded for LBG.\n"); exit(1); }

    int k = 1;
    //Centroid of universe
    for(int i=0; i<P; i++){
        long double sum = 0;
        for(int j=0; j<u_size; j++) sum += universe[j][i];
        codeBook[0][i] = sum / u_size;
    }

    //Splitting
    while(k < CB_SIZE){
        for(int i=0; i<k; i++){
            for(int j=0; j<P; j++){
                long double val = codeBook[i][j];
                codeBook[i][j] = val * (1.0 - epsilon);
                codeBook[i+k][j] = val * (1.0 + epsilon);
            }
        }
        k *= 2;

        long double prev_distortion = 999999, distortion = 0;
        int iter = 0;
        while(abs(prev_distortion - distortion) > 0.0001 && iter < 20){
            prev_distortion = distortion;
            distortion = 0;
            long double sums[CB_SIZE][P] = {0};
            int counts[CB_SIZE] = {0};

            for(int i=0; i<u_size; i++){
                long double min_d = DBL_MAX;
                int min_idx = 0;
                for(int c=0; c<k; c++){
                    long double d = get_dist(codeBook[c], universe[i]);
                    if(d < min_d) { min_d = d; min_idx = c; }
                }
                distortion += min_d;
                counts[min_idx]++;
                for(int j=0; j<P; j++) sums[min_idx][j] += universe[i][j];
            }

            for(int c=0; c<k; c++){
                if(counts[c] > 0){
                    for(int j=0; j<P; j++) codeBook[c][j] = sums[c][j] / counts[c];
                }
            }
            distortion /= u_size;
            iter++;
        }
        printf("Codebook size %d created. Distortion: %Lf\n", k, distortion);
    }
    
    ofstream out("my_codebook.txt");
    for(int i=0; i<CB_SIZE; i++){
        for(int j=0; j<P; j++) out << codeBook[i][j] << " ";
        out << endl;
    }
    out.close();
    printf("Codebook saved to my_codebook.txt\n");
}

void read_codebook(){
    ifstream in("my_codebook.txt");
    if(!in){
        printf("my_codebook.txt not found. Generating new one...\n");
        generate_codebook();
        ifstream in2("my_codebook.txt");
        for (int i = 0; i < CB_SIZE; i++) for (int j = 0; j < P; j++) in2 >> codeBook[i][j];
        in2.close();
    } else {
        for (int i = 0; i < CB_SIZE; i++) for (int j = 0; j < P; j++) in >> codeBook[i][j];
        in.close();
        printf("Codebook loaded successfully.\n");
    }
}

// HMM MATH (SCALED)

// SCALED FORWARD PROCEDURE
void forward_procedure(int iteration = -1, FILE *fp = NULL){
    int i, j, t;
    long double sum;
    long double scale[MAX_T+1]; 
    int index = O[1];
    P_O_given_Model = 0; 

    scale[1] = 0;
    for(i=1;i<=N;i++){
        Alpha[1][i] = Pi[i]*B[i][index];
        scale[1] += Alpha[1][i];
    }
    if(scale[1] > 0){
         for(i=1;i<=N;i++) Alpha[1][i] /= scale[1];
         P_O_given_Model += log(scale[1]); 
    } else {
         P_O_given_Model += -10000; 
    }

    for(t=1; t<T; t++){
        scale[t+1] = 0;
        for(j=1; j<=N; j++){
            sum = 0;
            for(i=1; i<=N; i++) sum += Alpha[t][i] * A[i][j];
            Alpha[t+1][j] = sum * B[j][O[t+1]];
            scale[t+1] += Alpha[t+1][j];
        }
        if(scale[t+1] > 0){
            for(j=1; j<=N; j++) Alpha[t+1][j] /= scale[t+1];
            P_O_given_Model += log(scale[t+1]); 
        } else {
            P_O_given_Model += -10000;
        }
    }
    
    if(P_O_given_Model > max_pobs_model){
        max_pobs_model = P_O_given_Model;
        test_ans = iteration;
    }

    if(iteration != -1){
        if(fp != NULL) fprintf(fp, "---> Digit %d ----- Log(P) : %g\n", iteration, P_O_given_Model);
    }
}

void backward_procedure(){
    int i, j, t, index;
    long double sum;
    for(i=1;i<=N;i++) Beta[T][i] = 1.0; 
    for(t=T-1;t>=1;t--){
        index = O[t+1];
        for(i=1;i<=N;i++){
            sum = 0;
            for(j=1;j<=N;j++) sum += B[j][index]*A[i][j]*Beta[t+1][j];
            Beta[t][i]=sum;
        }
        
    }
}

void calculate_gamma(){
    for(int t=1;t<=T;t++){
        for(int j=1;j<=N;j++){
            long double summation=0;
            for(int k=1;k<=N;k++) summation += Alpha[t][k] * Beta[t][k];
            if(summation == 0) Gamma[t][j] = 0;
            else Gamma[t][j]=(Alpha[t][j] * Beta[t][j])/summation;
        }
    }
}

void load_calculated_model(){
    int i, j;
    for(i=1;i<=N;i++) Pi[i]=Pibar[i];
    for(i=1;i<=N;i++) for(j=1;j<=N;j++) A[i][j]= Abar[i][j];
    for(i=1;i<=N;i++) for(j=1;j<=M;j++) B[i][j] = Bbar[i][j];
}

void reevaluate_model_parameters(){
    int i, j, k, t;
    long double sum1=0, sum2=0;
    for(i=1;i<=N;i++) Pibar[i] = Gamma[1][i];
    for(i=1; i<=N; i++){
        for(j=1; j<=N; j++){
            long double t1=0, t2=0;
            for(t=1; t<=T-1; t++){ t1+=Xi[t][i][j]; t2+=Gamma[t][i]; }
            if(t2!=0) Abar[i][j] = t1/t2;
        }
    }
    for(j=1;j<=N;j++){
        int count=0;
        long double max=0;
        int ind_j=0, ind_k=0;
        for(k=1;k<=M;k++){
            sum1=0; sum2=0;
            for(t=1;t<T;t++){ sum1 += Gamma[t][j]; if(O[t]==k) sum2 += Gamma[t][j]; }
            if(sum1!=0) Bbar[j][k] = sum2/sum1;
            if(Bbar[j][k]>max){ max=Bbar[j][k]; ind_j=j; ind_k=k; }
            if(Bbar[j][k]==0){ Bbar[j][k]=threshold; count++; }
        }
        Bbar[ind_j][ind_k] = max - count*threshold;
    }
    load_calculated_model();
}

void calculate_xi(){
    int i, j, t;
    long double summation[FRAMES + 1];
    for(t=1;t<=T;t++){
        summation[t] = 0;
        for(i=1;i<=N;i++) for(j=1;j<=N;j++) summation[t] += Alpha[t][i]*A[i][j]*B[j][O[t+1]]*Beta[t+1][j];
        for(i=1;i<=N;i++) for(j=1;j<=N;j++) 
            if(summation[t]!=0) Xi[t][i][j] = (Alpha[t][i]*A[i][j]*B[j][O[t+1]]*Beta[t+1][j])/summation[t];
    }
}

void viterbi(){
    for(int i=1; i<=N; i++){ Delta[1][i] = Pi[i] * B[i][O[1]]; Psi[1][i] = 0; }
    for(int j=1; j<=N; j++){
        for(int t=2; t<=T; t++){
            long double max=0, ti=0;
            int ind=0;
            for(int i=1; i<=N; i++){ ti = Delta[t-1][i] * A[i][j]; if(ti > max){ max=ti; ind=i; } }
            Delta[t][j] = max * B[j][O[t]];
            Psi[t][j] = ind;
        }
    }
    long double max=0;
    for(int i=1; i<=N; i++){ if(Delta[T][i] > max) { max = Delta[T][i]; Q[T] = i; } pstar = max; }
    for(int t=T-1; t>0; t--) Q[t] = Psi[t+1][Q[t+1]];
}

//FILE IO 
bool readA(const char *filename){
    ifstream fin(filename);
    if(!fin) return false;
    long double word; int row=1, col=1;
    while(fin >> word){ col=1; A[row][col++] = word; for(int i=2; i<=N; i++){ fin>>word; A[row][col++] = word; } row++; }
    fin.close(); return true;
}
bool readB(string filename){
    ifstream fin(filename);
    if(!fin) return false;
    long double words; int row=1, col=1;
    while(fin>>words){ col=1; B[row][col++] = words; for(int i=1; i<M; i++){ fin>>words; B[row][col++] = words; } row++; }
    fin.close(); return true;
}
bool readPi(string filename){
    ifstream fin(filename);
    if(!fin) return false;
    long double word; int col=1;
    while(fin >> word){ col=1; Pi[col++] = word; for(int i=1;i<N;i++){ fin>>word; Pi[col++] = word; } }
    fin.close(); return true;
}

void erase_all_model(){
    for(int i=1; i<=N; i++){
        for(int j=1; j<=N; j++) { A[i][j]=0; a_average[i][j]=0; Abar[i][j]=0; }
        for(int j=1; j<=M; j++) { B[i][j]=0; b_average[i][j]=0; Bbar[i][j]=0; }
        Pi[i]=0; Pibar[i]=0; pi_average[i]=0;
    }
}
void erase_model(){
    for(int i=1; i<=N; i++){
        for(int j=1; j<=N; j++) A[i][j] = 0;
        for(int j=1; j<=M; j++) B[i][j] = 0;
        Pi[i] = 0;
    }
}
void erase_avg_model(){
    for(int i=1; i<=N; i++){
        for(int j=1; j<=N; j++) a_average[i][j] = 0;
        for(int j=1; j<=M; j++) b_average[i][j] = 0;
        pi_average[i] = 0;
    }
}

void read_average_model(int digit){
    char filename[100];
    sprintf(filename, "output/avgmodels/digit_%d_A.txt", digit); readA(filename);
    sprintf(filename, "output/avgmodels/digit_%d_B.txt", digit); readB(filename);
    sprintf(filename, "output/avgmodels/digit_%d_PI.txt", digit); readPi(filename);
}

void initialize_model(int digit, int seq, const char *filename = "--"){
    if(strcmp(filename,"--") == 0){ readA(A_file); readB(B_file); readPi(PI_file); }
    else if(strcmp(filename,"avg") == 0){ read_average_model(digit); }
}

void add_to_avg_model(){
    for(int i=1; i<=N; i++){
        for(int j=1; j<=N; j++) a_average[i][j] += A[i][j];
        pi_average[i] += Pi[i];
        for(int j=1; j<=M; j++) b_average[i][j] += B[i][j];
    }
}

void dump_converged_model(FILE *fp){
    fprintf(fp, "---------------A Matrix----------------\n");
    for(int i=1; i<=N; i++){ for(int j=1; j<=N; j++) fprintf(fp,"%Le    ",A[i][j]); fprintf(fp,"\n"); }
    fprintf(fp, "---------------B Matrix----------------\n");
    for(int i=1; i<=N; i++){ for(int j=1; j<=M; j++) fprintf(fp, "%Le    ", B[i][j]); fprintf(fp, "\n"); }
    fprintf(fp, "---------------Pi values----------------\n");
    for (int i = 1; i <= N; i++) fprintf(fp, "%Le    ", Pi[i]);
}

void write_final_A_values(char filename[]){
    FILE *fp = fopen(filename, "w");
    for(int i=1; i<=N; i++){ for(int j=1; j<=N; j++) fprintf(fp, "%Le    ", A[i][j]); fprintf(fp, "\n"); }
    fclose(fp);
}
void write_final_B_values(char filename[]){
    ofstream out(filename);
    for(int i=1; i<=N; i++){ for(int j=1; j<=M; j++) out<<B[i][j]<<"    "; out<<endl; }
    out.close();
}
void write_final_pi_values(char filename[]){
    FILE *fp = fopen(filename, "w");
    for(int i=1; i<=N; i++) fprintf(fp, "%Le    ", Pi[i]);
    fclose(fp);
}

void dump_final_model(int seq, int digit){
    char f[100];
    sprintf(f, "output/digit %d/model_A_%d.txt", digit, seq); write_final_A_values(f);
    sprintf(f, "output/digit %d/model_B_%d.txt", digit, seq); write_final_B_values(f);
    sprintf(f, "output/digit %d/model_PI_%d.txt", digit, seq); write_final_pi_values(f);
}

void average_of_avg_model(int total_iterations){
    for(int i=1; i<=N; i++){
        for(int j=1; j<=N; j++) a_average[i][j] /= total_iterations;
        for(int j=1; j<=M; j++) b_average[i][j] /= total_iterations;
        pi_average[i] /= total_iterations;
    }
}

void dump_avg_model(int digit){
    char f[100];
    sprintf(f, "output/avgmodels/digit_%d_A.txt", digit);
    FILE *fp = fopen(f, "w");
    for(int i=1; i<=N; i++){ for(int j=1; j<=N; j++) fprintf(fp, "%Le    ", a_average[i][j]); fprintf(fp, "\n"); }
    fclose(fp);

    sprintf(f, "output/avgmodels/digit_%d_B.txt", digit);
    ofstream fout(f);
    for(int i=1; i<=N; i++){ for(int j=1; j<=M; j++) fout<<b_average[i][j]<<"    "; fout<<endl; }
    fout.close();

    sprintf(f, "output/avgmodels/digit_%d_PI.txt", digit);
    fp = fopen(f, "w");
    for(int i=1; i<=N; i++) fprintf(fp, "%Le    ", pi_average[i]);
    fclose(fp);
}



void get_DC_shift(){
    long int sample_count = 0;
    FILE *fp; char line[80]; double cValue;
    
    if(is_live_testing == 0) fp = fopen("silence.txt", "r");
    else fp = fopen("silence_file.txt", "r");
    
    if(fp == NULL){ printf("Error: Silence File not found\n"); exit(1); }
    dcShift = 0;
    while(!feof(fp)){
        fgets(line, 80, fp);
        cValue = atof(line);
        dcShift += cValue;
        sample_count++;
    }
    dcShift /= sample_count;
    fclose(fp);
}

void setupGlobal(char *filename){
    FILE *fp = fopen(filename, "r");
    if(fp == NULL){ printf("Error opening file %s\n", filename); return; }
    char line[100];
    mx = 0;
    while(!feof(fp)){
        fgets(line, 100, fp);
        if(!isalpha(line[0])){
            if(mx < abs(atoi(line))) mx = abs(atoi(line));
        }
    }
    if(mx==0) mx=1;
    nFactor = (double)LIMIT/mx;
    get_DC_shift(); 
    fclose(fp);
}

void calculate_tokhura_distance(long double cepstralCoeff[12], int index, FILE *fp){
    int  min_index = 0;
    long double min = DBL_MAX;
    long double sum[CB_SIZE] = { 0 };

    for(int j=0; j<CB_SIZE; j++){
        for(int i=0; i<P; i++){
            sum[j] += tokhuraWeights[i] * (cepstralCoeff[i] - codeBook[j][i])*(cepstralCoeff[i] - codeBook[j][i]);
        }
        if(sum[j] < min){ min = sum[j]; min_index = j; }
    }
    O[index] = min_index + 1;
    fprintf(fp, "%4d ", O[index]);
}

void calculate_Cis(){
    double sum=0;
    Ci[0]=log(Ri[0]*Ri[0]);
    for(int m=1;m<=P;m++){
        sum=0;
        for(int k=1;k<m;k++) sum += (k*Ci[k]*Ai[m-k])/(m*1.0);
        Ci[m]=Ai[m]+sum;
    }
}
void durbinAlgo(){
    double alpha[13][13],E[13],K[13];
    double sum = 0;
    E[0] = Ri[0];
    for(int i=1;i<=P;i++){
        sum=0;
        for(int j=1;j<=i-1;j++) sum += alpha[i-1][j]*Ri[i-j];    
        K[i]=(Ri[i]-sum)/E[i-1];
        alpha[i][i]=K[i];
        for(int j=1;j<=i-1;j++) alpha[i][j]=alpha[i-1][j] - K[i]*alpha[i-1][i-j];
        E[i]=(1-(K[i]*K[i]))*E[i-1];
    }
    for(int i=1;i<=P;i++) Ai[i]= alpha[P][i];
}
void calculate_Ris(double *samp){
    for(int m =0; m<=P; m++){
        Ri[m] = 0;
        for(int k=0; k<FRAME_SIZE-m; k++) Ri[m] += samp[k]*samp[k+m];
    }
}
void applyingRaisedSinWindow(){
    long double sum=0;
    for(int m=1;m<=P;m++){ sum = (P/2)*sin((PI*m)/P); Ci[m]*=sum; }    
}
void calculate_c_prime(double *samp){
    calculate_Ris(samp); durbinAlgo(); calculate_Cis(); applyingRaisedSinWindow();
}

void trim_digit_wave(){
    int cnt = 0;
    enSize = 0;
    double cEnergySum = 0;
    double max_energy = 0;
    for(int i=0; i<sSize; i++){
        double cEnergy = sample[i]*sample[i];
        cEnergySum += cEnergy;
        cnt++;
        if(cnt == 100){
            energy[enSize] = cEnergySum;
            if(cEnergySum > max_energy) max_energy = cEnergySum;
            enSize++;
            cEnergySum = 0;
            cnt = 0;
        }
    }
    double dynamic_threshold = max_energy * 0.05; 
    int startMarker = -1, endMarker = -1;
    for(int i=0; i<enSize-5; i++){
        if(energy[i] > dynamic_threshold && energy[i+1] > dynamic_threshold){ startMarker = i * 100; break; }
    }
    for(int i=enSize-1; i>5; i--){
        if(energy[i] > dynamic_threshold && energy[i-1] > dynamic_threshold){ endMarker = (i+1) * 100; break; }
    }
    if(startMarker == -1 || endMarker == -1){ startMarker = 0; endMarker = sSize; }

    sampSize = 0;
    ofstream out("trim.txt");
    for(int i=startMarker; i<endMarker; i++){
        if(i < sSize){ steadySamp[sampSize++] = sample[i]; out<<sample[i]<<endl; }
    }
    out.close();
}

void generate_obs_sequence(char *filename){
    int obs_ind = 1;
    FILE *op = fopen(filename, "w");
    if(op == NULL) { printf("Error: cannot open obs seq file\n"); exit(1); }
    trim_digit_wave();
    double fsamp[FRAME_SIZE];
    for(int i=0; i<sampSize; i++){
        for(int j=0; j<320; j++) fsamp[j] = steadySamp[i++];
        calculate_c_prime(fsamp);
        calculate_tokhura_distance(Ci, obs_ind++, op);
    }
    T = (sampSize/320);
    fprintf(op, "\n");
    fclose(op);
}

//TRAINING FUNCTION 
void training(){
    char filename[100], line[100], obs_file[100], dump_file[100];
    erase_all_model();
    
    for(int d = 0; d<=9; d++){
        erase_model();
        sprintf(dump_file, "results/training/training_digit_%d.txt", d);
        FILE *dig_dump = fopen(dump_file, "w");
        cout << "Training Digit " << d << "..." << endl;

        for(int u = 1; u <= TRAIN_FILES_COUNT; u++){
            sprintf(filename, "254101038_dataset/English/txt/254101038_E_%d_%d.txt", d, u);
            FILE *f = fopen(filename, "r");
            if(f == NULL){ printf("Issue in opening file %s", filename); exit(1); }
            setupGlobal(filename);
            sSize = 0;
            while(!feof(f)){
                fgets(line, 100, f);
                if(!isalpha(line[0])){
                    double normalizedX = floor((atof(line)-dcShift)*nFactor);
                    sample[sSize++] = (long)normalizedX;
                }
            }
            fclose(f);
            sprintf(obs_file, "output/obs_seq/HMM_OBS_SEQ_%d_%d.txt", d, u);
            generate_obs_sequence(obs_file);
            
            if(train == 0) initialize_model(d, 1, "--");
            else initialize_model(d, 1, "avg");

            int iteration = 1;
            pstar = 0, prev_p_star = -1;
            while(pstar > prev_p_star && iteration < 1000){
                iteration++; prev_p_star = pstar; 
                forward_procedure(); backward_procedure(); viterbi();
                calculate_xi(); calculate_gamma(); reevaluate_model_parameters();
            }
            add_to_avg_model();
            dump_final_model(u, d);
        }
        fclose(dig_dump);
        average_of_avg_model(TRAIN_FILES_COUNT);
        dump_avg_model(d);
        erase_avg_model();
    }
    train++;
}

void test_prediction(){
    test_ans = 0;
    max_pobs_model = -1.0e300; // Initialize to negative infinity for Log Probs
    
    for(int k = 0; k<=9; k++){
        read_average_model(k);
        forward_procedure(k); 
    }
    printf("Detected digit: %d\n", test_ans);
}

void testing(){
    char filename[100], line[100], test_file[100];
    int correctAns = 0;
    for(int d = 0; d<=9; d++){
        sprintf(test_file, "results/testing/offline/offline_testing_digit_%d.txt", d);
        FILE *fp = fopen(test_file, "w");
        correctAns = 0;
        cout << "Testing Digit " << d << "..." << endl;
        for(int j = 1; j<=10; j++){ 
            sprintf(filename, "254101038_dataset/English/txt/254101038_E_%d_%d.txt", d, j);
            FILE *f = fopen(filename, "r");
            if(f == NULL){ printf("Issue in opening file %s", filename); exit(1); }
            setupGlobal(filename); sSize = 0;
            while(!feof(f)){
                fgets(line, 100, f);
                if(!isalpha(line[0])){
                    double normalizedX = floor((atof(line)-dcShift)*nFactor);
                    sample[sSize++] = (long)normalizedX;
                }
            }
            fclose(f);
            generate_obs_sequence("output/live_test/obs_seq.txt");
            test_ans = 0; max_pobs_model = -1.0e300;
            for(int k = 0; k<=9; k++){ read_average_model(k); forward_procedure(k, fp); erase_avg_model(); }
            if(test_ans == d) correctAns++;
        }
        printf("Accuracy for Digit %d: %lf %% \n", d, (correctAns / 10.0f)*100);
        fclose(fp);
    }
}

void live_testing(){
    char line[100];
    printf("\n----------Live testing----------\n");
    system("Recording_Module.exe 3 input.wav input_file.txt");
    initialize_model(0, 0, "--");
    
    FILE *fp_sil = fopen("silence_file.txt", "r");
    if(fp_sil == NULL){ printf("Error: silence_file.txt missing\n"); return; }
    double tempVal; long int tempCount = 0; dcShift = 0;
    while(!feof(fp_sil)){ fgets(line, 80, fp_sil); tempVal = atof(line); dcShift += tempVal; tempCount++; }
    dcShift /= tempCount; fclose(fp_sil);

    FILE *f = fopen("input_file.txt", "r");
    if(f == NULL){ printf("Issue in opening input_file.txt"); exit(1); }
    mx = 0;
    while(!feof(f)){ fgets(line, 100, f); if(!isalpha(line[0])){ if(mx < abs(atoi(line))) mx = abs(atoi(line)); } }
    fseek(f, 0, SEEK_SET);
    if(mx == 0) mx = 1; nFactor = (double)LIMIT/mx;
    sSize = 0;
    while(!feof(f)){ fgets(line, 100, f); if(!isalpha(line[0])){ double normalizedX = floor((atof(line)-dcShift)*nFactor); sample[sSize++] = (long)normalizedX; } }
    fclose(f);

    if(sSize < 1000) { printf("Error: Recording too short.\n"); return; }
    generate_obs_sequence("output/live_test/obs_seq.txt");
    cout << "Obs Seq: "; for(int i=1; i<=T; i++) cout << O[i] << " "; cout << endl;
    test_prediction();
}

// MAIN
int main(){
    create_directory_structure();
    create_defaults_if_missing();
    char com_dump_path[100];
    sprintf(com_dump_path, "results/training/common_dump.txt");
    common_dump = fopen(com_dump_path, "w");
    
    read_codebook(); 
    
    char choice;
    while(1){
        cout << "\n--------------------------------------\n";
        cout << "Press 1. for Automated Test (Offline)\n";
        cout << "Press 2. for Live Testing\n";
        cout << "Press 3. for TRAINING (Run this FIRST!)\n";
        cout << "Press 4. to Exit\n";
        cout << "Enter your choice: "; 
        cin >> choice;

        switch(choice){
            case '1': testing(); break;
            case '2':
                {
                    char silChoice; cout << "Record new silence? (y/n): "; cin >> silChoice;
                    if(silChoice == 'y' || silChoice == 'Y' || environment_known == 0){
                        printf("recording silence (3s)...\n");
                        system("Recording_Module.exe 3 silence.wav silence_file.txt");    
                        environment_known = 1;
                    }
                    printf("Speak Digit after Enter...\n"); system("pause");
                    is_live_testing = 1; live_testing(); is_live_testing = 0; break;
                }
            case '3': 
                cout << "Starting Training...\n"; training(); cout << "Training Complete.\n"; break;
            case '4': return 0;
        }
    }
    return 0;
}