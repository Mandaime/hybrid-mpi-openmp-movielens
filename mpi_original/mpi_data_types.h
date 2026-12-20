
void CreateMPItype_WatchedMovie(MPI_Datatype * MPI_WatchedMovie){
    int blocklengths[2] = {1,1};
    MPI_Datatype types[2] = {MPI_INT,MPI_FLOAT};
    MPI_Aint offsets[2];

	WatchedMovie p;
	MPI_Aint base_addr;
	
	MPI_Get_address(&p,&base_addr);	
	MPI_Get_address(&p.Movie_Id,&offsets[0]);	
	MPI_Get_address(&p.Score,&offsets[1]);	

	for(int i=0;(i < 2);i++){
		offsets[i] -= base_addr;
	}

    MPI_Type_create_struct(2, blocklengths, offsets, types, MPI_WatchedMovie);
    MPI_Type_commit(MPI_WatchedMovie);
	return;
}

void CreateMPItype_User(MPI_Datatype MPI_WatchedMovie, MPI_Datatype * MPI_User){
	
    int blocklengths[3] = {1,1,MaxWatchedMovies};
    MPI_Datatype types[3] = {MPI_INT,MPI_INT,MPI_WatchedMovie};
    MPI_Aint offsets[3];

	User p;
	MPI_Aint base_addr;
	
	MPI_Get_address(&p,&base_addr);	
	MPI_Get_address(&p.User_Id,&offsets[0]);	
	MPI_Get_address(&p.NbWatchedMovies,&offsets[1]);	
	MPI_Get_address(&p.LastWatchedMovies,&offsets[2]);	

	for(int i=0;(i < 3);i++){
		offsets[i] -= base_addr;
	}

    MPI_Type_create_struct(3, blocklengths, offsets, types, MPI_User);
    MPI_Type_commit(MPI_User);
	return;
}


void CreateMPItype_Movie(MPI_Datatype * MPI_Movie){
	
    int blocklengths[7] = {1,1,1,1,MaxGenres,1,100};
    MPI_Datatype types[7] = {MPI_INT,MPI_INT,MPI_FLOAT,MPI_INT,MPI_INT,MPI_INT,MPI_CHAR};
    MPI_Aint offsets[7];

	Movie p;
	MPI_Aint base_addr;
	
	MPI_Get_address(&p,&base_addr);	
	MPI_Get_address(&p.Movie_Id,&offsets[0]);	
	MPI_Get_address(&p.Release_date,&offsets[1]);	
	MPI_Get_address(&p.Vote_average,&offsets[2]);	
	MPI_Get_address(&p.Vote_count,&offsets[3]);	
	MPI_Get_address(&p.Genres,&offsets[4]);	
	MPI_Get_address(&p.NbGenres,&offsets[5]);	
	MPI_Get_address(&p.Title,&offsets[6]);	

	for(int i=0;(i < 7);i++){
		offsets[i] -= base_addr;
	}

    MPI_Type_create_struct(7, blocklengths, offsets, types, MPI_Movie);
    MPI_Type_commit(MPI_Movie);
	return;
}


void CreateMPItype_Couple(MPI_Datatype * MPI_Couple){
    int blocklengths[2] = {1,1};
    MPI_Datatype types[2] = {MPI_INT,MPI_INT};
    MPI_Aint offsets[2];

	Couple p;
	MPI_Aint base_addr;
	
	MPI_Get_address(&p,&base_addr);	
	MPI_Get_address(&p.State,&offsets[0]);	
	MPI_Get_address(&p.Symbol,&offsets[1]);	

	for(int i=0;(i < 2);i++){
		offsets[i] -= base_addr;
	}

    MPI_Type_create_struct(2, blocklengths, offsets, types, MPI_Couple);
    MPI_Type_commit(MPI_Couple);
	return;
}

void CreateMPItype_MC(MPI_Datatype MPI_Couple, MPI_Datatype * MPI_MC){
	
    int blocklengths[2] = {1,MaxWatchedMovies};
    MPI_Datatype types[2] = {MPI_INT,MPI_Couple};
    MPI_Aint offsets[2];

	MC p;
	MPI_Aint base_addr;
	
	MPI_Get_address(&p,&base_addr);	
	MPI_Get_address(&p.NbCouples,&offsets[0]);	
	MPI_Get_address(&p.Elements,&offsets[1]);	

	for(int i=0;(i < 2);i++){
		offsets[i] -= base_addr;
	}

    MPI_Type_create_struct(2, blocklengths, offsets, types, MPI_MC);
    MPI_Type_commit(MPI_MC);
	return;
}

