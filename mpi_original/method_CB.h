#define MaxClustersGenres 6              /* Max number of clusters for the movie genres */    
#define	SizeOfUserVector 93
#define SizeOfMovieVector 4

// Sampling of the Release_date to obtain the corresponding symbol
int SymbolOf_Release_date(int Release_date){
	int symbol;
	
	if(Release_date <= 1979)symbol = 1;
	else if((1980 <= Release_date)&&(Release_date <= 1985))symbol = 2; 
	else if((1986 <= Release_date)&&(Release_date <= 1990))symbol = 3; 
	else if((1991 <= Release_date)&&(Release_date <= 1995))symbol = 4; 
	else if((1996 <= Release_date)&&(Release_date <= 2000))symbol = 5; 
	else if((2001 <= Release_date)&&(Release_date <= 2005))symbol = 6; 
	else if((2006 <= Release_date)&&(Release_date <= 2010))symbol = 7; 
	else if((2011 <= Release_date)&&(Release_date <= 2015))symbol = 8; 
	else if((2016 <= Release_date)&&(Release_date <= 2020))symbol = 9; 
	else if(2021 <= Release_date)symbol = 10; 
	
	return symbol;
}


// Sampling of the Vote_average to obtain the corresponding symbol
int SymbolOf_Vote_average(float Vote_average){
	int symbol;
	
	if((0.0 <= Vote_average)&&(Vote_average <= 0.5))symbol = 1;
	else if((0.5 < Vote_average)&&(Vote_average <= 1.0))symbol = 2; 
	else if((1.0 < Vote_average)&&(Vote_average <= 1.5))symbol = 3; 
	else if((1.5 < Vote_average)&&(Vote_average <= 2.0))symbol = 4; 
	else if((2.0 < Vote_average)&&(Vote_average <= 2.5))symbol = 5; 
	else if((2.5 < Vote_average)&&(Vote_average <= 3.0))symbol = 6; 
	else if((3.0 < Vote_average)&&(Vote_average <= 3.5))symbol = 7; 
	else if((3.5 < Vote_average)&&(Vote_average <= 4.0))symbol = 8; 
	else if((4.0 < Vote_average)&&(Vote_average <= 4.5))symbol = 9; 
	else if(4.5 < Vote_average)symbol = 10; 
	
	return symbol;
}


// Sampling of the Vote_count to obtain the corresponding symbol
int SymbolOf_Vote_count(int Vote_count){
	int symbol;
	
	if((0 <= Vote_count)&&(Vote_count <= 2500))symbol = 1;
	else if((2501 <= Vote_count)&&(Vote_count <= 5000))symbol = 2; 
	else if((5001 <= Vote_count)&&(Vote_count <= 10000))symbol = 3; 
	else if((10001 <= Vote_count)&&(Vote_count <= 15000))symbol = 4; 
	else if((15001 <= Vote_count)&&(Vote_count <= 20000))symbol = 5; 
	else if((20001 <= Vote_count)&&(Vote_count <= 25000))symbol = 6; 
	else if((25001 <= Vote_count)&&(Vote_count <= 30000))symbol = 7; 
	else if((30001 <= Vote_count)&&(Vote_count <= 40000))symbol = 8; 
	else if((40001 <= Vote_count)&&(Vote_count <= 50000))symbol = 9; 
	else if(50001 <= Vote_count)symbol = 10; 
	
	return symbol;
}

// Sampling and clustering of the Genres to obtain the corresponding symbol
int SymbolOf_Genres(int Genres[MaxGenres], int NbGenres, int FrequencyOfGenres[MaxGenres], int TheGenres[MaxGenres], int NbClusters){
	int Binary[MaxClustersGenres], i,j,k,symbol,Cluster[MaxGenres];
	
	for(i=0;(i < NbGenres);i++){
		
		k = 0;
		while(Genres[i] != TheGenres[k]){
			k++;
		}

		if(7000 <= FrequencyOfGenres[k]) Cluster[i] = 1;
		else if((3000 <= FrequencyOfGenres[k])&&(FrequencyOfGenres[k] < 7000)) Cluster[i] = 2;
		else if((2000 <= FrequencyOfGenres[k])&&(FrequencyOfGenres[k] < 3000)) Cluster[i] = 3;
		else if((1300 <= FrequencyOfGenres[k])&&(FrequencyOfGenres[k] < 2000)) Cluster[i] = 4;
		else if((1000 <= FrequencyOfGenres[k])&&(FrequencyOfGenres[k] < 1300)) Cluster[i] = 5;
		else if(FrequencyOfGenres[k] < 1000) Cluster[i] = 6;
	}

	for(j=0;(j < NbClusters);j++){
		Binary[j] = 0;
	}
	
	for(i=0;(i < NbGenres);i++){
		Binary[Cluster[i]-1] = 1;
	}

	symbol = Binary[0];
	for(j=1;(j < NbClusters);j++){
		symbol = 2*symbol + Binary[j];
	}
	
	return symbol;
}

// Frequency of the movie genres in the dataset
int FrequencyOf_Genres(Movie TheMovies[MaxMovies], int NbMovies, int FrequencyOfGenres[MaxGenres], int TheGenres[MaxGenres]){
	int i, j, k, Nb_Genres;
	
	Nb_Genres = 0;
	for(i=0;(i < NbMovies);i++){
		for(k=0;(k < TheMovies[i].NbGenres);k++){
			j=0;
			while((j < Nb_Genres)&&(TheMovies[i].Genres[k] != TheGenres[j])){
				j++;
			}
			if(j < Nb_Genres){
				FrequencyOfGenres[j] += 1;
			}else{
				TheGenres[j] = TheMovies[i].Genres[k];
				FrequencyOfGenres[j] = 1;
				Nb_Genres++;
			}
		}
	}
	
	/**
	// Displays the frequencies
	for(i=0;(i < Nb_Genres);i++){
		printf("%i|%i\n",TheGenres[i],FrequencyOfGenres[i]);
	}
	**/
	
	return Nb_Genres;
}

// Index of a movie in the array 'TheMovies' according to its 'Movie_Id'
int IndexOfMovie(int Movie_Id, Movie TheMovies[MaxMovies], int NbMovies){
	int k;
	
	for (k = 0; k < NbMovies; k++) {
		if(TheMovies[k].Movie_Id == Movie_Id){
			return k;
		}
	}
	return -1;
}

// Constructs the Markov chain associated with each user u
int ConstructMCofUser(int IndexFeature, User u, MC * TheMC, int SequenceOfUser[MaxLenMC], Movie TheMovies[MaxMovies], int NbMovies, int FrequencyOfGenres[MaxGenres], int TheGenres[MaxGenres], int NbClustersGenres){
	int i, MovieIndex, state;
	
	(*TheMC).NbCouples = u.NbWatchedMovies;
	
	for(i=0;(i < u.NbWatchedMovies);i++){
		/* States */
		state = StateOf(u.LastWatchedMovies[i].Score);
		(*TheMC).Elements[i].State = state;
		
		/* Symbols */
		MovieIndex = IndexOfMovie(u.LastWatchedMovies[i].Movie_Id,TheMovies,NbMovies);
		if(MovieIndex != -1){
			switch(IndexFeature){
				case 0:{
					/* Release date */
					(*TheMC).Elements[i].Symbol = SymbolOf_Release_date(TheMovies[MovieIndex].Release_date);
					break;				
				}
				case 1:{
					/* Vote average */
					(*TheMC).Elements[i].Symbol = SymbolOf_Vote_average(TheMovies[MovieIndex].Vote_average);
					break;				
				}
				case 2:{
					/* Vote count */
					(*TheMC).Elements[i].Symbol = SymbolOf_Vote_count(TheMovies[MovieIndex].Vote_count);
					break;				
				}
				case 3:{
					/* Genres */
					(*TheMC).Elements[i].Symbol = SymbolOf_Genres(TheMovies[MovieIndex].Genres,TheMovies[MovieIndex].NbGenres,FrequencyOfGenres,TheGenres,NbClustersGenres);
					
					break;				
				}
				default:{
					return -1;				
				}
			}
			
					
			SequenceOfUser[i] = (*TheMC).Elements[i].Symbol - 1;
		}
	}
	return 0;
}


// Constructs all the initial HMMs associated with each user
int InitialHMMofUser(int IndexFeature, MC TheMCofUser, HMM * Lambda){
	int i,j,k,State,NextState,Symbol,From[MaxStates],UseOfState[MaxStates];
	double Sum;
	
	(*Lambda).N = 5; 
		
	if(IndexFeature == 3){
		/* Genres */
		(*Lambda).M = 63;  /* 2^(NbClusters) - 1 */
	}else{
		(*Lambda).M = 10;
	}
	
	for(i=0;(i < (*Lambda).N);i++){
		(*Lambda).Pi[i] = 0.0;
		From[i] = 0;
		UseOfState[i] = 0;
		for(j=0;(j < (*Lambda).N);j++){
			(*Lambda).A[i][j] = 0.0;
		}
		for(j=0;(j < (*Lambda).M);j++){
			(*Lambda).B[i][j] = 0.0;
		}
	}
		
	if(TheMCofUser.NbCouples == 1){
		State = TheMCofUser.Elements[0].State - 1;
		Symbol = TheMCofUser.Elements[0].Symbol - 1;

		UseOfState[State] += 1;
		(*Lambda).Pi[State] += 1.0;
		(*Lambda).B[State][Symbol] += 1.0;
	}else if(TheMCofUser.NbCouples >= 2){
		for(j=0;(j < TheMCofUser.NbCouples);j++){
			if(j != TheMCofUser.NbCouples -1){
				State = TheMCofUser.Elements[j].State - 1;
				NextState = TheMCofUser.Elements[j+1].State - 1;
				Symbol = TheMCofUser.Elements[j].Symbol - 1;

				From[State] += 1;
				UseOfState[State] += 1;
				(*Lambda).A[State][NextState] += 1.0;
				(*Lambda).B[State][Symbol] += 1.0;
				
				if(j == 0){
					(*Lambda).Pi[State] += 1.0;
				}
			}else{
				State = TheMCofUser.Elements[j].State - 1;
				Symbol = TheMCofUser.Elements[j].Symbol - 1;
				UseOfState[State] += 1;
				(*Lambda).B[State][Symbol] += 1.0;
			}
		}	
	}
	for(i=0;(i < (*Lambda).N);i++){
		(*Lambda).Pi[i] /= (1+Epsi);
		for(j=0;(j < (*Lambda).N);j++){
			(*Lambda).A[i][j] /= (From[i]+Epsi);
		}
	}
	for(j=0;(j < (*Lambda).N);j++){
		for(k=0;(k < (*Lambda).M);k++){
			(*Lambda).B[j][k] /= (UseOfState[j]+Epsi);
		}
	}

	/* Readjustment of Pi */
	Sum = 0.0;
	for(i=0;(i < (*Lambda).N);i++){
		Sum += (*Lambda).Pi[i];
	}	
	Sum = fabs(1.0 - Sum)/(*Lambda).N;
	for(i=0;(i < (*Lambda).N);i++){
		(*Lambda).Pi[i] += Sum;
	}	
		
	/* Readjustment of A */
	for(i=0;(i < (*Lambda).N);i++){
		Sum = 0.0;
		for(j=0;(j < (*Lambda).N);j++){
			Sum += (*Lambda).A[i][j];
		}
		Sum = fabs(1.0 - Sum)/(*Lambda).N;
		for(j=0;(j < (*Lambda).N);j++){
			(*Lambda).A[i][j] += Sum;
		}	
	}	
		
	/* Readjustment of B */
	for(j=0;(j < (*Lambda).N);j++){
		Sum = 0.0;
		for(k=0;(k < (*Lambda).M);k++){
			Sum += (*Lambda).B[j][k];
		}
		Sum = fabs(1.0 - Sum)/(*Lambda).M;
		for(k=0;(k < (*Lambda).M);k++){
			(*Lambda).B[j][k] += Sum;
		}	
	}
		
	/* Not necessary at this level */
	StationaryDistribution(Lambda);
	
	return (*Lambda).M;
}	
