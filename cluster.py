import pandas as pd
import seaborn as sns

import sys
import os

import numpy as np
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE
from nltk.tokenize import TweetTokenizer

from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder

from sklearn.utils.random import sample_without_replacement
from sklearn.decomposition import PCA
from sklearn.neighbors import LocalOutlierFactor


def load_chunks(directory):
    chunk_dfs = []
    for name in sorted(os.listdir(directory)):
        sub_directory = os.path.join(directory, name)
        if os.path.isdir(sub_directory):
            for filename in sorted(os.listdir(sub_directory)):
                with open(os.path.join(sub_directory, filename), "r", encoding="utf-8") as f:
                    chunk = pd.read_csv(f, encoding = "utf-8", header=0)
                    chunk_dfs.append(chunk)
        elif name.endswith(".csv"):
            chunk = pd.read_csv(os.path.join(directory, name), encoding = "utf-8", header=0)
            chunk_dfs.append(chunk)

    return pd.concat(chunk_dfs)


def get_twitter_ids():
   file_names = ['tweets-2020-11-27.csv',
               'tweets-2020-11-28.csv',
               'tweets-2020-11-29.csv',
               'tweets-2020-11-30.csv',
               'tweets-2020-12-01.csv',
               'tweets-2020-12-02.csv']

   for name in file_names:
      tweet_file = pd.read_csv(name, header=0)
      tweet_ids = tweet_file["tweet_id"].values

      np.savetxt(name[:-4] + "-out.txt", tweet_ids, fmt="%d")


def lev_dist(user_name, screen_name):
   user_name = str(user_name)
   screen_name = str(screen_name)

   user_length = len(user_name)
   screen_length = len(screen_name)

   distance = np.zeros((user_length + 1, screen_length + 1), dtype=int)

   distance[:, 0] = range(user_length + 1) 
   distance[0, :] = range(screen_length + 1)

   for j in range(1, screen_length + 1):
      for i in range(1, user_length + 1):
         if (user_name[i - 1] == screen_name[j - 1]):
            distance[i, j] = min(distance[i - 1, j] + 1,
                                 distance[i, j - 1] + 1,
                                 distance[i - 1, j - 1])
         else:
            distance[i, j] = min(distance[i - 1, j] + 1,
                                 distance[i, j - 1] + 1,
                                 distance[i - 1, j - 1] + 1)

   return distance[-1, -1]


def preprocess_data():

   # Inline function for standard deviation since Pandas
   # uses a sample DOF, whereas we need population DOF
   def std(x):
      return np.std(x)

   # Read in two files; the VoterFraud2020 dataset and the hydrated dataset
   print("Reading both datasets...")

   hydrated_set = load_chunks("./hydrations/")
   voter_set = load_chunks("./tweets/")

   # Inner join the two
   print("Joining datasets...")

   voter_set = voter_set.rename(columns={'tweet_id': 'id'})
   joined_files = voter_set.join(hydrated_set.set_index("id"), on='id', how='inner')

   # Filter out only those not in community zero
   print("Filtering non-promoter tweets...")
   filtered = joined_files.loc[~joined_files['user_community'].isin([0, np.NaN])]
   
   # Now remove all columns not relevant to us
   print("Removing irrelevant columns...")
   combined = filtered.drop(columns=['id', 'user_community', 'user_active_status', 'retweet_count_metadata',
                                    'quote_count_metadata', 'retweet_count_by_community_0',
                                    'quote_count_by_community_0', 'retweet_count_by_community_1',
                                    'quote_count_by_community_1', 'retweet_count_by_community_2',
                                    'quote_count_by_community_2', 'retweet_count_by_community_3',
                                    'quote_count_by_community_3', 'retweet_count_by_community_4',
                                    'quote_count_by_community_4', 'retweet_count_by_suspended_users',
                                    'quote_count_by_suspended_users', 'coordinates', 'media',
                                    'in_reply_to_screen_name', 'in_reply_to_status_id', 'favorite_count',
                                    'in_reply_to_user_id', 'place', 'possibly_sensitive', 'lang',
                                    'user_screen_name.1', 'user_time_zone', 'user_urls',
                                    'retweet_count', 'retweet_id', 'retweet_screen_name', 'source',
                                    'tweet_url', 'user_created_at', 'user_description',

                                    # Comment out for when we want to include content features
                                    #'hashtags', 'urls', 'text'
                                    ])

   # Get the contents
   print("Getting tweet content...")
   content_hashtags = combined[['user_screen_name', 'hashtags']].fillna("")

   content_urls = combined[['user_screen_name', 'urls']].fillna("")
   content_text = combined[['user_screen_name', 'text']].fillna("")

   # Convert the text to number of occurences
   print("Getting number of hashtags and URLs...")
   content_hashtags["hashtags"] = content_hashtags.apply(lambda row: len(str(row["hashtags"]).split()), axis=1)
   content_urls["urls"] = content_urls.apply(lambda row: len(str(row["urls"]).split()), axis=1)

   # We have to do some extra parsing for the text itself
   tk = TweetTokenizer(reduce_len=True)
   
   texts = content_text["text"].tolist()
   text_info = np.zeros((len(texts), 3))

   print("Beginning text parsing...")
   for index, text in enumerate(texts):
      tokens = tk.tokenize(text)
      token_info = np.zeros((3,))

      for token in tokens:
         token_info[0] = token_info[0] + 1

         if (token.isalnum()):
            token_info[1] = token_info[1] + 1
         elif (not token.isascii()):
            token_info[2] = token_info[2] + 1
      
      text_info[index] = token_info

   print("Converting parse analysis to DataFrame...")
   items = pd.DataFrame(data=text_info, columns=['tokens', 'filtered', 'emojis'])
   merged_text_content = pd.concat([content_text.reset_index(), items], axis=1).set_index('index')

   # Get statistics on usage
   print("Getting statistics on hashtags...")
   statistics_hashtags = content_hashtags.groupby(['user_screen_name']).agg(['mean', std, 'min', 'median', 'max'])

   print("Getting statistics on urls...")
   statistics_urls = content_urls.groupby(['user_screen_name']).agg(['mean', std, 'min', 'median', 'max'])

   print("Getting statistics on parsing results...")
   statistics_text = merged_text_content.groupby(['user_screen_name']).agg(['mean', std, 'min', 'median', 'max'])

   # Some cleanup on the column naming and merging
   statistics_hashtags.columns = [f"{x}_{y}" for x, y in statistics_hashtags.columns.to_flat_index()]
   statistics_urls.columns = [f"{x}_{y}" for x, y in statistics_urls.columns.to_flat_index()]
   statistics_text.columns = [f"{x}_{y}" for x, y in statistics_text.columns.to_flat_index()]
   
   combined = combined.drop(columns=['hashtags', 'urls', 'text'])
   merged_content = statistics_hashtags.join([statistics_urls, statistics_text], how='inner')

   print(statistics_hashtags.head())
   print('\n')
   print(statistics_urls.head())
   print('\n')
   print(statistics_text.head())
   print('\n')
   print(merged_content.head())
   #sys.exit()

   # Convert out Twitter timestamps to Python Datetime objects
   print("Converting Twitter timestamps...")
   combined["created_at"] = combined["created_at"].astype('datetime64[ns]') 
   combined["created_at"] = combined.created_at.dt.to_pydatetime()

   # Calculate statistics about our users tweets
   print("Calculating statistical information on tweeting behavior...")
   statistics = combined.groupby([pd.Grouper(key='user_screen_name'), 
                                 pd.Grouper(key='created_at', freq='D')]).size().groupby(level=0).agg(['mean', std, 'min', 'median', 'max'])
   
   # Remove users with only 1 tweet since they are useless
   print("Removing tweets with invalid entries...")
   #statistics = statistics[statistics['std'].notna()]

   # Get the most recent value for all other columns and combine statistics
   print("Merging original values with statistical ones...")

   recent_values = combined.groupby(['user_screen_name']).tail(1)
   combined = recent_values.set_index('user_screen_name').join(statistics, how='inner')
   combined = combined.join(merged_content, how='inner')

   # Compute our new values
   print("Computing new features...")
   combined["location_enabled"] = combined.apply(lambda row: pd.notna(row["user_location"]), axis=1)

   # Names
   combined["screen_name_length"] = combined.apply(lambda row: len(str(row.name)), axis=1)
   combined["user_name_length"] = combined.apply(lambda row: len(str(row["user_name"])), axis=1)

   print("Computing Levenschtein distances...")
   combined["name_distances"] = combined.apply(lambda row: lev_dist(row["user_name"], row.name), axis=1)

   print("Getting digits...")
   combined["num_digits"] = combined.apply(lambda row: sum(map(str.isdigit, row.name)), axis=1)
   combined = combined.drop(columns=['user_location', 'user_name', 'created_at'])

   # Map the boolean values to labeled integers
   combined["user_default_profile_image"] = combined["user_default_profile_image"].replace({True: 1, False: 0})

   combined["user_verified"] = combined["user_verified"].replace({True: 1, False: 0})
   combined["location_enabled"] = combined["location_enabled"].replace({True: 1, False: 0})

   print(combined.head())
   print(combined.info())
   # Save to pickle file
   combined.to_pickle("./dummy1_new.pkl")


def bot_detection():
   print("Reading file")
   users = pd.read_pickle("./dummy1_new.pkl")
   
   if (not os.path.isfile("./tsne1.npy")):
      embedding = TSNE(n_components=2, perplexity=100, init='pca')
      p_users = embedding.fit_transform(users)

      np.save("tsne1.npy", p_users)

   p_users = np.load("./tsne1.npy", 'r')

   #plt.figure()
   #plt.scatter(p_users[:, 0], p_users[:, 1], c="red", s=20, edgecolor='k')
   #plt.show()
   
   scaler = StandardScaler()
   p_users = scaler.fit_transform(p_users)
   
   plt.figure()
   plt.scatter(p_users[:, 0], p_users[:, 1], c="red", s=20, edgecolor='k')
   plt.show()

   clf = LocalOutlierFactor(n_neighbors=100)
   y_pred = clf.fit_predict(p_users)

   users["results"] = y_pred

   users_bot = users[users["results"] == -1]
   users_normal = users[users["results"] == 1]

   print(users_bot.mean(axis=0))
   print(users_normal.mean(axis=0))

   colors = np.array(['#377eb8', '#ff7f00'])

   plt.figure()
   plt.scatter(p_users[:, 0], p_users[:, 1], c=colors[(y_pred + 1) // 2], s=20, edgecolor='k')
   plt.show()

   print(users_bot.head(10))


if __name__ == "__main__":
   if (not os.path.isfile("./dummy1_new.pkl")):
      preprocess_data()
   
   bot_detection()