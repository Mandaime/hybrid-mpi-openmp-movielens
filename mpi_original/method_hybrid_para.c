#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <float.h>
#include <ctype.h>
#include <time.h>
#include <mpi.h>
#include <stddef.h>

#include "hmm.h"
#include "method_CF.h"
#include "method_CB.h"
#include "mpi_data_types.h"

#define MaxFeatures 4        /* Max number of movie or user features */
#define MaxProcs 8           /* Max number of processors */

#define SmallMaxUsers MaxUsers/MaxProcs + MaxUsers%MaxProcs

/**
      ---------------------   MOVIELENS-20M PARALLEL V1 ---------------------
________________________________________________________________________________________________   
   Compilation command line (512 Mb of stack memory are required) :

   macOS:   mpicc -O2 -Wl,-stack_size,0x20000000 -o method_hybrid_para method_hybrid_para.c
   Windows: C:\mingw64\bin\gcc.exe  -Wl,--stack,524288000 -o method_hybrid_para.exe method_hybrid_para.c -lmsmpi -lkernel32
________________________________________________________________________________________________   
   Execution command line:

   mpiexec -n 8 ./method_hybrid_para TmaxMovies MaxIterations SaveHMMs movieFile
                            RecentUsersSeqFile NbFeatures_CB
					         
________________________________________________________________________________________________   
   Example of execution (same settings as main_program.sh):

   mpiexec -n 8 ./method_hybrid_para 50 0 movies.data recent_users_seq.txt 4
________________________________________________________________________________________________   
**/

int main(int NbArg, char ** MesArg) {
	/* MPI variables */
	int NbProcs,leader, rank;
	int IdMessage[MaxProcs], IdMsg;
	MPI_Status status;
	
	/* General variables */
	FILE *f, *g, *h;
	int i,j,k,l,m,n,NbMovies, NbUsers,NbRatings, TmaxWatchedMovies, SaveHMMs;
	int IndexFeature, MaxIterations;
	char Index[5], HMM_Init_FileName[100],HMM_FileName[100],FeatureVector_FileName[100];
	char FinalVectors_FileName[100];
	double Vect[SmallMaxUsers][MaxSymbols], epsilon = 1e-10;
	HMM Lambda_Init,Lambda;
	double start_time, end_time, Duration;
	Movie TheMovies[MaxMovies];
	User TheUsers[MaxUsers];
	MC TheMC[SmallMaxUsers];
	
	/* CF variables */
	double MovieVectors[MaxMovies][SizeOfMovieVector];
	
	/* CB variables */
	int NbClusters, NbFeatures_CB, NbGenres, FrequencyOfGenres[MaxGenres];
	int NbSymbols_CB, TheGenres[MaxGenres], Sequence[MaxLenMC];
	double UserVectors[MaxUsers][SizeOfUserVector];
	char MC_FileName[100];
	
	/********************************************************************************  
	   
	                              Program initialization
	   
	********************************************************************************/
    MPI_Init(&NbArg, &MesArg);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &NbProcs);

	start_time = MPI_Wtime(); 

	// Reading the maximum number of iterations for the HMM training
	MaxIterations = atoi(MesArg[2]);
	// Reading the flag that determines if the HMMs must be saved
	SaveHMMs = atoi(MesArg[3]);
	// Reading the number of movie features
	NbFeatures_CB =  atoi(MesArg[6]);
	// Setting the number of genres clusters
	NbClusters = 6;
	
	// Verifying if the number processors is sufficient
	if(NbProcs < NbFeatures_CB){
		if(rank == 0){
			printf("Unsufficient number of processors.\n");
		}
        MPI_Abort(MPI_COMM_WORLD,-1);
		return -1;
	}
	
	// The leader is processor 0
	leader = 0;
	
	// Each processor reads the maximum number of movies watched by a user
	TmaxWatchedMovies = atoi(MesArg[1]);
	if((TmaxWatchedMovies > MaxWatchedMovies)||(TmaxWatchedMovies <= 10)){
		TmaxWatchedMovies = MaxWatchedMovies;
	}
	
	/*
		Creation of new MPI datatypes
	*/
	
	MPI_Datatype MPI_Movie;
	CreateMPItype_Movie(&MPI_Movie);

	MPI_Datatype MPI_WatchedMovie;
	CreateMPItype_WatchedMovie(&MPI_WatchedMovie);

	MPI_Datatype MPI_User;
	CreateMPItype_User(MPI_WatchedMovie,&MPI_User);
	
	MPI_Datatype MPI_Couple;
	CreateMPItype_Couple(&MPI_Couple);

	MPI_Datatype MPI_MC;
	CreateMPItype_MC(MPI_Couple,&MPI_MC);

	/********************************************************************************  
	   
	                              Starting of the CF sub-system
	   
	********************************************************************************/

	if(rank == leader){
		/* Creation of the final vectors file by the leader */
		strcpy(FinalVectors_FileName,"MovieVectors.csv");
		h = fopen(FinalVectors_FileName, "wt");
		if(!h){
			printf("%s file\n",FinalVectors_FileName);
			return -1;
		} 

		end_time = MPI_Wtime();
		Duration = end_time-start_time;
		printf("Initialization time = %.2f s\n",Duration);

		start_time = MPI_Wtime();
				
		/**
			The leader reads data from the dataset
		**/

		printf("\n======= Reading the DATASET =======\n");

		/* Insertion of the vote averages and the vote counts in the dataset */ 
		//EditMoviesFile("movies_original.data","movies.data","ratings_movies.csv");
		
		NbMovies = ReadMovies(MesArg[4],TheMovies);
		printf("%i Movies\n",NbMovies);

		NbUsers = ReadUsers(MesArg[5],TheUsers);
		printf("%i Users\n",NbUsers);

		NbGenres = FrequencyOf_Genres(TheMovies,NbMovies,FrequencyOfGenres,TheGenres);
		printf("%i Genres\n",NbGenres);
		
		end_time = MPI_Wtime();
		Duration = end_time-start_time;
		printf("\nData access time CF = %.2f s\n",Duration);

		start_time = MPI_Wtime();


		printf("\n======= Construction of the MOVIE VECTORS =======\n");
	
		for(i=0;(i < NbMovies);i++){
			MovieVectors[i][0] = SymbolOf_Release_date(TheMovies[i].Release_date);
			MovieVectors[i][1] = SymbolOf_Vote_average(TheMovies[i].Vote_average);
			MovieVectors[i][2] = SymbolOf_Vote_count(TheMovies[i].Vote_count);
			MovieVectors[i][3] = SymbolOf_Genres(TheMovies[i].Genres,TheMovies[i].NbGenres,FrequencyOfGenres,TheGenres,NbClusters);
		}
	
		for(i=0;(i < NbMovies);i++){
			fprintf(h,"%i,",TheMovies[i].Movie_Id);
			fprintf(h,"%.0f,",MovieVectors[i][0]);
			fprintf(h,"%g,",MovieVectors[i][1]);
			fprintf(h,"%.0f,",MovieVectors[i][2]);
			fprintf(h,"%.0f\n",MovieVectors[i][3]);
		}
		fclose(h);	

		end_time = MPI_Wtime();
		Duration = end_time-start_time;
		printf("\nMovie vector computation time = %.2f s\n",Duration);
	}
	
	/********************************************************************************  
	   
	                              Starting of the CB sub-system
	   
	********************************************************************************/
	start_time = MPI_Wtime();


	// Initialization of the message identifiers
	if(rank == leader){
		for(j=leader+1;(j<leader+NbProcs);j++){
			IdMessage[j] = 0;
		}
	}else{
		IdMsg = 0;
	}
	

	if(rank == leader){
		printf("\n======= Learning the SEQUENTIAL USER PREFERENCES =======\n");
	}	

	
	/**
		The leader broadcasts data to all the other processors
	**/
	// Sending the number of movies
	MPI_Bcast(&(NbMovies),1,MPI_INT,leader,MPI_COMM_WORLD);
	// Sending the movies
	MPI_Bcast(TheMovies,NbMovies,MPI_Movie,leader,MPI_COMM_WORLD);
	// Sending the number of users
	MPI_Bcast(&(NbUsers),1,MPI_INT,leader,MPI_COMM_WORLD);
	// Sending the users
	MPI_Bcast(TheUsers,NbUsers,MPI_User,leader,MPI_COMM_WORLD);
	// Sending the number of genres
	MPI_Bcast(&(NbGenres),1,MPI_INT,leader,MPI_COMM_WORLD);
	// Sending the frequency of each genre
	MPI_Bcast(FrequencyOfGenres,NbGenres,MPI_INT,leader,MPI_COMM_WORLD);
	// Sending the genre list
	MPI_Bcast(TheGenres,NbGenres,MPI_INT,leader,MPI_COMM_WORLD);

	/**
		Each processor computes its partial user feature vectors
	**/

	int users_per_rank = NbUsers / NbProcs;
	int start_user = rank*users_per_rank;
	int end_user = (rank == NbProcs-1) ? NbUsers : start_user + users_per_rank;
	int nb_users = end_user - start_user;

	for(IndexFeature=0;(IndexFeature < NbFeatures_CB);IndexFeature++){

		if(rank == leader){
			/* Creation of the MCs file by the leader */
			snprintf(Index, sizeof(Index), "%d", IndexFeature + 1);
			strcpy(MC_FileName,"MCsFile_CB_");
			strcat(MC_FileName,Index);
			strcat(MC_FileName,".txt");
			f = fopen(MC_FileName, "wt");
			if(!f){
				printf("Unable to create the MCs file for the CB sub-system\n",rank);
				MPI_Abort(MPI_COMM_WORLD,-1);
				return -1;
			} 
			
			/* Creation of the feature vectors file by all the processors except the leader */
			snprintf(Index, sizeof(Index), "%d", IndexFeature + 1);
			strcpy(FeatureVector_FileName,"FeatureVectors_CB_");
			strcat(FeatureVector_FileName,Index);
			strcat(FeatureVector_FileName,".dat");
			g = fopen(FeatureVector_FileName, "wt");
			if(!g){
				printf("Unable to create the feature vectors file for the CB sub-system\n",rank);
				MPI_Abort(MPI_COMM_WORLD,-1);
				return -1;
			} 
		}	
		
		
		for(i=start_user;(i < end_user);i++){
			/* Construction of the Markov chain of each user */
			ConstructMCofUser(IndexFeature,TheUsers[i],&(TheMC[i - start_user]),Sequence,TheMovies,NbMovies,FrequencyOfGenres,TheGenres,NbClusters);
			
			/*  Construction of the initial HMMs of each movie */
			NbSymbols_CB = InitialHMMofUser(IndexFeature,TheMC[i - start_user],&Lambda_Init);
			
			/* Training the HMM if possible */
			if(TheMC[i - start_user].NbCouples >= 2){
				Baum_Welch_Mono(Lambda_Init,Sequence,TheUsers[i].NbWatchedMovies,epsilon,MaxIterations,&(Lambda));
			}else{
				CopyHMM(&(Lambda),Lambda_Init);
			}

			/* Computing the feature vector */
			VectorHMM(Lambda,Vect[i - start_user]);
			
			/* Saving the HMMs */
			if(SaveHMMs == 1){
				snprintf(Index, sizeof(Index), "%d", TheUsers[i].User_Id);
				strcpy(HMM_Init_FileName,"HMM_Init_user");
				strcpy(HMM_FileName,"HMM_user");
				strcat(HMM_Init_FileName,Index);
				strcat(HMM_FileName,Index);
				
				snprintf(Index, sizeof(Index), "%d", IndexFeature + 1);
				strcat(HMM_Init_FileName,"_feature");
				strcat(HMM_FileName,"_feature");
				strcat(HMM_Init_FileName,Index);
				strcat(HMM_FileName,Index);
				
				strcat(HMM_Init_FileName,".dat");
				strcat(HMM_FileName,".dat");

				SaveHMMtxt(Lambda_Init,HMM_Init_FileName);
				SaveHMMtxt(Lambda,HMM_FileName);
			}
		}
		
		if(rank != leader){
			/* Sending the Markov chains to the leader */
			MPI_Send(&(TheMC[0]),nb_users,MPI_MC,leader,IdMsg++,MPI_COMM_WORLD);
			/* Sending the feature vectors to the leader */
			MPI_Send(&(Vect[0][0]),nb_users*MaxSymbols,MPI_DOUBLE,leader,IdMsg++,MPI_COMM_WORLD);
		}else{
			/* The leader saves its data */
			for(i=start_user;(i < end_user);i++){
				// Saving the MC
				fprintf(f,"delta(u_%i,%i):\t",TheUsers[i].User_Id,IndexFeature+1);
				DisplayMCfile(TheMC[i - start_user],&f);

				// Saving the feature vector
				fprintf(g,"%i,[",TheUsers[i].User_Id);
				for(k=0;(k < Lambda.M);k++){
					fprintf(g,"%g",Vect[i - start_user][k]);
					if(k != Lambda.M-1){
					fprintf(g,",");
					}else{
						fprintf(g,"]\n");
					}
				}
			}
			
			/* The leader saves the data of the other processors */
			for(j=leader+1;(j<leader+NbProcs);j++){
				
				int start_u = j*users_per_rank;
				int end_u = (j == leader+NbProcs-1) ? NbUsers : start_u + users_per_rank;	
				int nb_u = end_u - start_u;

				/* Receiving the MCs of processor j */
				MPI_Recv(&(TheMC[0]),nb_u,MPI_MC,j,IdMessage[j]++,MPI_COMM_WORLD,&status);
				/* Receiving the feature vectors of processor j */
				MPI_Recv(&(Vect[0][0]),nb_u*MaxSymbols,MPI_DOUBLE,j,IdMessage[j]++,MPI_COMM_WORLD,&status);

				for(i=start_u;(i < end_u);i++){
					// Saving the MC
					fprintf(f,"delta(u_%i,%i):\t",TheUsers[i].User_Id,IndexFeature+1);
					DisplayMCfile(TheMC[i - start_u],&f);

					// Saving the feature vector
					fprintf(g,"%i,[",TheUsers[i].User_Id);
					for(k=0;(k < Lambda.M);k++){
						fprintf(g,"%g",Vect[i - start_u][k]);
						if(k != Lambda.M-1){
						fprintf(g,",");
						}else{
							fprintf(g,"]\n");
						}
					}
				}
			}
			
			// Closing the MCs file
			fclose(f);
			// Closing the user partial feature vector file
			fclose(g);
		}

		MPI_Barrier(MPI_COMM_WORLD);
	}
	/**
		The leader displays the time cost
	**/
	MPI_Barrier(MPI_COMM_WORLD);
	if(rank == leader){
		end_time = MPI_Wtime();
		Duration = end_time-start_time;
		printf("\nHMM training and user vectors computation time = %.2f s\n",Duration);
        printf("############################################################################\n");
	}

    MPI_Type_free(&MPI_Movie);
    MPI_Type_free(&MPI_WatchedMovie);
    MPI_Type_free(&MPI_User);
    MPI_Type_free(&MPI_Couple);
    MPI_Type_free(&MPI_MC);

	MPI_Finalize();
	return 0;
}
