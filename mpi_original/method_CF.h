#define MaxUsers MaxLenMC                /* Max number of users */ 
#define MaxMovies 27300                  /* Max number of movies */ 
#define MaxFeatures 4                    /* Max number of features (CF or CB) */
#define MaxGenres 25                     /* Max number of movie genres */ 

// A movie watched by a user
typedef struct WatchedMovie{      
	int Movie_Id;                    	 
	float Score;  
} WatchedMovie;

// A user
typedef struct User{      
	int User_Id;  
	int NbWatchedMovies;   	
	WatchedMovie LastWatchedMovies[MaxWatchedMovies];
} User;

// A movie
typedef struct Movie{      
	int Movie_Id;                    	 
	int Release_date;  
	float Vote_average;
	int Vote_count;
	int Genres[MaxGenres];
	int NbGenres;
	char Title[100];
} Movie;

/*
	Computes the vote averages and the vote counts of each movie
*/
int Get_VoteAverages_VoteCounts(char * WatchedMoviesFileName, float * TheVoteAverages, int * TheVoteCounts){
	FILE *f;
	int i,j,user_id,movie_id,timestamp;
	char c;
	float rating;
	
	for(i=0;(i<MaxLenMC);i++){
		TheVoteAverages[i] = 0.0;
		TheVoteCounts[i] = 0;
	}

	f = fopen(WatchedMoviesFileName, "rt");
	if(!f){
		printf("%s\n",WatchedMoviesFileName);
		return -1;
	} 
	
	// Skipping the first line
	do{
		fscanf(f,"%c",&c);
	}while(c != '\n');
	
	i = 0;
	while(!feof(f)){
		fscanf(f,"%i,%i,%f,%i\n",&movie_id,&user_id,&rating,&timestamp);
		TheVoteCounts[movie_id] += 1;
		TheVoteAverages[movie_id] += rating;
		i++;
	}
	fclose(f);

	for(j=0;(j<MaxLenMC);j++){
		if(TheVoteCounts[j] != 0){
			TheVoteAverages[j] /= TheVoteCounts[j];
		}
	}
	return i;
}

/*
	Edits the movie data file by adding the vote averages and the vote counts
*/
int EditMoviesFile(char * MoviesFileName, char * EditedMoviesFileName, char * RatingFileName){
	FILE *f, *g;
	int i,movie_id,release_date, * TheVoteCounts;
	float * TheVoteAverages;
	char c;
	
	f = fopen(MoviesFileName, "rt");
	if(!f){
		printf("%s\n",MoviesFileName);
		return -1;
	} 
		
	g = fopen(EditedMoviesFileName, "wt");
	if(!g){
		printf("%s\n",EditedMoviesFileName);
		return -1;
	} 
	TheVoteCounts =  (int *)malloc(MaxLenMC*sizeof(int));
	TheVoteAverages =  (float *)malloc(MaxLenMC*sizeof(float));
	
	Get_VoteAverages_VoteCounts(RatingFileName,TheVoteAverages,TheVoteCounts);

	i = 0;
	fscanf(f,"%i,%i,",&movie_id,&release_date);
	while(!feof(f)){
		fprintf(g,"%i,%i,",movie_id,release_date);
		fprintf(g,"%.2f,%i,",TheVoteAverages[movie_id],TheVoteCounts[movie_id]);
		do{
			fscanf(f,"%c",&c);
			fprintf(g,"%c",c);
		}while(c != '\n');
		i++;
		if(!feof(f)){
			fscanf(f,"%i,%i,",&movie_id,&release_date);
		}
	}
	fclose(f);
	fclose(g);
	
	free(TheVoteCounts);
	free(TheVoteAverages);
	return i;
}

// Reads the movie data 
int ReadMovies(char * MoviesFileName, Movie TheMovies[MaxMovies]){
	FILE * f;
	int i,j,k,Genre;
	char c;
	
	f = fopen(MoviesFileName, "rt");
	if(!f){
		printf("%s\n",MoviesFileName);
		return -1;
	} 
	i = 0;

	while(!feof(f)){
		fscanf(f,"%i,%i,",&(TheMovies[i].Movie_Id),&(TheMovies[i].Release_date));
		fscanf(f,"%g,%i,{",&(TheMovies[i].Vote_average),&(TheMovies[i].Vote_count));
		j = 0;
		do{
			fscanf(f,"%i%c",&Genre,&c);
			TheMovies[i].Genres[j] = Genre;
			j++;
			if((c != ',')&&(c != '}')){
				printf("Movie genre format [line %i] [movie_id %i]\n",i+1,TheMovies[i].Movie_Id);
				return -1;
			}
		}while(c != '}');
		TheMovies[i].NbGenres = j;
		
		fscanf(f,",#");
		k = 0;
		do{
			fscanf(f,"%c",&c);
			if(c != '#'){
				TheMovies[i].Title[k] = c;
				k++;
			}
		}while(c != '#');
		TheMovies[i].Title[k] = 0;
		fscanf(f,"\n");
		i++;
	}

	fclose(f);
	return i;
}


// Reads the user data 
int ReadUsers(char * UserSequentialFileName, User TheUsers[MaxUsers]){
	FILE * f;
	int i,j,k;
	float x;
	char c, val[50];
	
	f = fopen(UserSequentialFileName, "rt");
	if(!f){
		printf("%s\n",UserSequentialFileName);
		return -1;
	} 

	i = 0;
	while(!feof(f)){
		if(!feof(f)){
			fscanf(f,"%i ",&k);
			TheUsers[i].User_Id = k;
			j = 0;
			do{
				fscanf(f,"(%i,%f)",&k,&x);
				TheUsers[i].LastWatchedMovies[j].Movie_Id = k;
				TheUsers[i].LastWatchedMovies[j].Score = x;
				j++;
				fscanf(f,"%c",&c);
				if((c != '\n')&&(c != ' ')){
					printf("%s: Format error at line %i\n",UserSequentialFileName,i+1);
					return -2;
				}
			}while(c != '\n');
			TheUsers[i].NbWatchedMovies = j;
			i++;
		}
	}
	fclose(f);
	return i-1;
}

// Sampling of the Score to obtain the corresponding state
int StateOf(float Score){
	int state;
	
	if((0.0 <= Score)&&(Score <= 1.0))state = 1;
	else if((1.0 < Score)&&(Score <= 2.0))state = 2; 
	else if((2.0 < Score)&&(Score <= 3.0))state = 3; 
	else if((3.0 < Score)&&(Score <= 4.0))state = 4; 
	else if(4.0 < Score)state = 5; 
	
	return state;
}

