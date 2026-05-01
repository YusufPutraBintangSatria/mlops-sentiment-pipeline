FROM tensorflow/serving

COPY ./ypbintangs-pipeline/serving_model /models/sentiment
ENV MODEL_NAME=sentiment
