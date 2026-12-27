"""
Builds the table of FreeSurfer subcortical volumes (aseg) for the OpenBHB healthy controls, with
the same subcortical ROIs as in BIOBD-BSNIP, one csv per OpenBHB study, then one concatenated csv.
Used to train the normative models of SBM subcortical ROIs.

Paper:     normative modeling (Methods; Results, "Normative modeling preprocessing")
Inputs:    FreeSurfer aseg.stats of each OpenBHB study, aseg_stats_volume.csv of BIOBD and BSNIP
           (for the ROI list), OpenBHB participants and train/test site labels, OpenBHB transcoding table
Outputs:   <study>_aseg.csv for each study, concatenated_aseg_all_openBHBsites.csv
Run after: none

WARNING: running this script overwrites concatenated_aseg_all_openBHBsites.csv if it already exists
(the per-study csv files are only written if they don't exist yet).
"""

import os
import warnings
import pandas as pd

PATH_TO_SAVE_DF="/neurospin/signatures/2024_petiton_biobd-bsnip-predict-dx/data/processed/"
ASEG_BIOBD="/neurospin/psy/biobd/derivatives/fsstats/aseg_stats_volume.csv"
ASEG_ABIDE = "/neurospin/psy/abide1/derivatives/fsreconall_stats/aseg_stats_volume.csv" 
ASEG_BSNIP="/neurospin/psy/bsnip1/derivatives/fsstats/ses-V1/aseg_stats_volume.csv"
TESTSITELABELS="/neurospin/hc/openBHB/test_site_labels_v1.tsv"
TRAINSITELABELS= "/neurospin/hc/openBHB/train_site_labels_v1.tsv"
PARTICIPANTS = "/neurospin/hc/openBHB/participants.tsv"
TRANSCODING="/neurospin/hc/.TRANSCODING/transcoding_openbhb.tsv"
ASEG_ABIDE2 = "/neurospin/hc/workspace/openbhb_abide2/aseg_stats.csv"

def get_df(aseg_stats_path):
    columns = None
    data = []
    # Read the file line by line
    with open(aseg_stats_path, 'r') as file:
        for line in file:
            if line.startswith("# ColHeaders"):
                columns = line.strip().split()[2:]  # Extract column names after "# ColHeaders"
            elif not line.startswith("#"):  # Skip lines starting with "#"
                data.append(line.strip().split())

        # Create a DataFrame if columns are found
        if columns:
            df = pd.DataFrame(data, columns=columns)
            df_new = pd.DataFrame([df["Volume_mm3"].values], columns=df["StructName"].values)
        else:
            raise ValueError(f"No column headers found in the file: {aseg_stats_path}")
            
    return df_new


def get_name_studies():
    transcoding = pd.read_csv(TRANSCODING, delimiter='\t')
    name_studies = {study:study for study in list(transcoding["study"].unique()) if study not in ["corr","gsp"]}
    name_studies["corr"]="CoRR"
    name_studies["gsp"]="GSP"
    return name_studies

def get_list_ROI_BIOBDBSNIP():

    exclude_elements= ['BrainSegVolNotVentSurf', 'BrainSegVol', 'BrainSegVolNotVent', 'TotalGrayVol', 'SubCortGrayVol',\
                'MaskVol', 'BrainSegVol-to-eTIV','MaskVol-to-eTIV','EstimatedTotalIntraCranialVol','SupraTentorialVol', 'SupraTentorialVolNotVent',\
                'SupraTentorialVolNotVentVox','lhCortexVol', 'rhCortexVol', 'CortexVol','lhCerebralWhiteMatterVol', 'rhCerebralWhiteMatterVol',\
                'CerebralWhiteMatterVol','lhSurfaceHoles', 'rhSurfaceHoles','SurfaceHoles', 'Left-WM-hypointensities', 'Right-WM-hypointensities',\
                'Left-non-WM-hypointensities', 'Right-non-WM-hypointensities','non-WM-hypointensities','WM-hypointensities']
    df = pd.read_csv(ASEG_BSNIP)
    df = df.drop(columns=exclude_elements)
    df=df.rename(columns={'Measure:volume': 'participant_id'})
    cols_SBM = list(df.columns)
    
    df2 = pd.read_csv(ASEG_BIOBD)
    df2 = df2.drop(columns=exclude_elements+['lhCorticalWhiteMatterVol', 'rhCorticalWhiteMatterVol', 'CorticalWhiteMatterVol'])
    df2=df2.rename(columns={'Measure:volume': 'participant_id'})
    cols_SBM2 = list(df2.columns)
    assert (cols_SBM==cols_SBM2)
    """
    returns : ['participant_id', 'Left-Lateral-Ventricle', 'Left-Inf-Lat-Vent', 'Left-Cerebellum-White-Matter', 'Left-Cerebellum-Cortex', 
    'Left-Thalamus-Proper', 'Left-Caudate', 'Left-Putamen', 'Left-Pallidum', '3rd-Ventricle', '4th-Ventricle', 'Brain-Stem', 'Left-Hippocampus',
      'Left-Amygdala', 'CSF', 'Left-Accumbens-area', 'Left-VentralDC', 'Left-vessel', 'Left-choroid-plexus', 'Right-Lateral-Ventricle', 'Right-Inf-Lat-Vent', 
      'Right-Cerebellum-White-Matter', 'Right-Cerebellum-Cortex', 'Right-Thalamus-Proper', 'Right-Caudate', 'Right-Putamen', 'Right-Pallidum', 
      'Right-Hippocampus', 'Right-Amygdala', 'Right-Accumbens-area', 'Right-VentralDC', 'Right-vessel', 'Right-choroid-plexus', '5th-Ventricle', 
      'Optic-Chiasm', 'CC_Posterior', 'CC_Mid_Posterior', 'CC_Central', 'CC_Mid_Anterior', 'CC_Anterior']
    """
    return cols_SBM

def save_df_abide2():
    """
        save abide2 subcortical ROIs to csv file
    """
    abide2 = pd.read_csv(ASEG_ABIDE2)
    abide2=abide2.rename(columns={'Measure:volume': 'participant_id'})
    abide2=abide2.rename(columns={'Left-Thalamus': 'Left-Thalamus-Proper'})
    abide2=abide2.rename(columns={'Right-Thalamus': 'Right-Thalamus-Proper'})
    abide2['participant_id'] = abide2['participant_id'].str.replace('sub-', '', regex=False)

    
    cols = get_list_ROI_BIOBDBSNIP()
    if not os.path.exists(PATH_TO_SAVE_DF+"abide2_aseg.csv"):
        abide2[cols].to_csv(PATH_TO_SAVE_DF+"abide2_aseg.csv", index=False) 

def save_df_abide1():
    """
        save abide1 subcortical ROIs to csv file
    """
    
    abide1 = pd.read_csv(ASEG_ABIDE)
    abide1=abide1.rename(columns={'Measure:volume': 'study_id'})
    abide1=abide1.rename(columns={'Left-Thalamus': 'Left-Thalamus-Proper'})
    abide1=abide1.rename(columns={'Right-Thalamus': 'Right-Thalamus-Proper'})
    abide1['study_id'] = abide1['study_id'].str.replace('sub-', '', regex=False)

    transcoding_= pd.read_csv(TRANSCODING, delimiter='\t')
    study_df = transcoding_[transcoding_["study"]=="abide1"]
    mergeddf= pd.merge(abide1, study_df[["study_id","participant_id"]], on='study_id', how = "inner")
    abide1 = mergeddf.drop(columns=["study_id"])
    
    cols = get_list_ROI_BIOBDBSNIP()

    if not os.path.exists(PATH_TO_SAVE_DF+"abide1_aseg.csv"):
        abide1[cols].to_csv(PATH_TO_SAVE_DF+"abide1_aseg.csv", index=False) 


def create_dataframes_by_study():
    """
        - creates a dataframe for each study of OpenBHB and save it to PATH_TO_SAVE_DF
        - has to be run before running concatenate_all_df()
    """
    transcoding_= pd.read_csv(TRANSCODING, delimiter='\t')
    name_studies_ = get_name_studies()
    for k,v in name_studies_.items():
        if k!="abide1" and k!="abide2":
            print(v)
            volumes_df = pd.DataFrame()
            path = "/neurospin/psy/"+v+"/derivatives/fsreconall/"
            study_df = transcoding_[transcoding_["study"]==k]
            print(study_df)
            list_subject_ids = study_df["study_id"].to_list()
            cpt=0
            list_openBHB_ids = []
            for subject in list_subject_ids:
                if k == "corr":
                    ses = study_df[study_df["study_id"]==subject]["ses"].to_list()[0]
                    run = study_df[study_df["study_id"]==subject]["run"].to_list()[0]
                    filepath = path+"ses-"+str(ses)+"_run-"+str(run)+"/sub-"+str(subject)+"/stats/aseg.stats"

                if k == "mpi-leipzig":
                    # in the transcoding table, mpi-leipzig study ids are missing their leading 0
                    ses = study_df[study_df["study_id"]==subject]["ses"].to_list()[0]
                    filepath = path+"ses-0"+str(ses)+"/sub-0"+str(subject)+"/stats/aseg.stats"
                    
                if k not in ["corr","mpi-leipzig"]:
                    filepath = path+"sub-"+str(subject)+"/stats/aseg.stats"

                if not os.path.exists(filepath):
                    print("filepath doesn't exist "+filepath)
                    continue
                else :
                    list_openBHB_ids.append(study_df[study_df["study_id"]==subject]["participant_id"].to_list()[0])
                    if cpt==0: volumes_df = get_df(filepath)
                    else : 
                        df_to_append = get_df(filepath)
                        if list(volumes_df.columns) == list(df_to_append.columns):
                            volumes_df = pd.concat([volumes_df, df_to_append], ignore_index=True)
                cpt+=1
            
            volumes_df.insert(0, 'participant_id', list_openBHB_ids)
            print(volumes_df)
            volumes_df=volumes_df.rename(columns={'Left-Thalamus': 'Left-Thalamus-Proper'})
            volumes_df=volumes_df.rename(columns={'Right-Thalamus': 'Right-Thalamus-Proper'})
            cols = get_list_ROI_BIOBDBSNIP()
            
            if not os.path.exists(PATH_TO_SAVE_DF+k+'_aseg.csv'):
                volumes_df[cols].to_csv(PATH_TO_SAVE_DF+k+'_aseg.csv', index=False)  # index=False prevents saving the index column
        
def concatenate_all_df():
    """
        - create_dataframes_by_study() must have been executed beforehand to generate dataframes for all studies
        - generates a df with all OpenBHB aseg (subcortical ROI) data available 
        for the studies included in the cohort (OpenBHB) 
    """
    name_studies_ = get_name_studies()
    list_dataframes = []
    for k,v in name_studies_.items():
        print(k)
        df = pd.read_csv(PATH_TO_SAVE_DF+k+'_aseg.csv')
        df.insert(0, 'site', k)
        df['participant_id'] = df['participant_id'].astype(str)

        list_dataframes.append(df)
    result = pd.concat(list_dataframes,ignore_index=True)
    
    print(result)
    if os.path.exists(PATH_TO_SAVE_DF+"concatenated_aseg_all_openBHBsites.csv"):
        warnings.warn("overwriting existing file: "+PATH_TO_SAVE_DF+"concatenated_aseg_all_openBHBsites.csv")
    result.to_csv(PATH_TO_SAVE_DF+"concatenated_aseg_all_openBHBsites.csv",index=False)

def main():
    # build one aseg csv per OpenBHB study, then the concatenated csv
    save_df_abide1()
    save_df_abide2()
    create_dataframes_by_study()
    concatenate_all_df()

    # check: OpenBHB participants without subcortical ROI values
    participants = pd.read_csv(PARTICIPANTS, delimiter='\t')
    trainlabels = pd.read_csv(TRAINSITELABELS, delimiter='\t')
    testlabels = pd.read_csv(TESTSITELABELS, delimiter='\t')

    # get participants for train and test splits of OpenBHB
    participants_train_df = pd.merge(participants, trainlabels, on='participant_id', how = "inner")
    participants_test_df = pd.merge(participants, testlabels, on='participant_id', how = "inner")
    assert len(participants_train_df)==3985
    assert len(participants_test_df)==666
    participants_test_df_ids = list(participants_test_df["participant_id"].values)
    participants_train_df_ids = list(participants_train_df["participant_id"].values)
    
    # OpenBHB aseg dataframe for all SBM subcortical ROIs available
    path = PATH_TO_SAVE_DF+"concatenated_aseg_all_openBHBsites.csv"
    df = pd.read_csv(path)# dataframe generated with concatenate_all_df() function (in this file)
    print("OpenBHB subcortical ROI:\n", df)
    
    # separate subcortical ROIs in train and test splits
    aseg_train = pd.merge(df, participants_train_df,on='participant_id')
    aseg_test = pd.merge(df, participants_test_df,on='participant_id')
   
    # get participant_ids for OpenBHB subjects for which subcortical ROIs are missing
    ids_missing_tr = [e for e in participants_train_df_ids if e not in list(aseg_train["participant_id"].values)]
    ids_missing_te = [e for e in participants_test_df_ids if e not in list(aseg_test["participant_id"].values)]

    print("ids that are supposed to be in OpenBHB train set but don't have aseg values (printing only the first 10): ", \
          ids_missing_tr[:10], " there are ", len(ids_missing_tr), " of them.")
    print("ids that are supposed to be in OpenBHB test set but don't have aseg values (printing only the first 10) : ", \
          ids_missing_te[:10], " there are ", len(ids_missing_te), " of them.")
          
if __name__ == '__main__':
    main()
