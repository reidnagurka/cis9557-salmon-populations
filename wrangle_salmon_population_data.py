import pandas as pd
import kagglehub
from pathlib import Path
import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt

# data from https://www.kaggle.com/datasets/middlehigh/salmon-population/data

def load_data() -> pd.DataFrame:
    path = kagglehub.dataset_download("middlehigh/salmon-population")
    return pd.concat([pd.read_excel(f) for f in Path(path).iterdir() if f.name.endswith('.xlsx')], ignore_index=True)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df[['SPECIES', 'YEAR', 'NUMBER_OF_SPAWNERS', 'RUN_TIMING', 'FRACWILD', 'CATCH']]
    df = df[df['YEAR'] >= 2000]
    # per NOTE with dataset: All -99 data values represent a "null" or non-observed data point.
    for col in df.columns:
        df[col] = df[col].replace({-99: np.nan})

    # standardize species-names
    df['SPECIES'] = df['SPECIES'].str.split(' ').str[0]
    df['SPECIES'] = df['SPECIES'].replace({'steelhead': 'Steelhead'})

    # set summer/fall runtime to fall since it is Chinook only
    df['RUN_TIMING'] = df['RUN_TIMING'].replace({'summer/fall': 'fall'})

    # we want data for all the columns to make plots neat
    df = df.dropna(how='any')

    # most accurate would probably be to aggregate data to account for differences in spelling. For the purposes of this exercise just drop duplicates
    df = df.drop_duplicates()
    return df.sort_values(by=['YEAR', 'SPECIES', 'RUN_TIMING'])


if __name__ == "__main__":
    # load and clean data
    df = load_data()
    df = clean_data(df)
    # save df to CSV for uploading to Tableau
    df.to_csv(r'salmon_populations.csv', index=False)
    # test what seaborn pairplots look like
    sns.pairplot(df.drop(columns=['YEAR']))
    plt.show()