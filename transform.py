
import tensorflow as tf
import tensorflow_transform as tft

LABEL_KEY = 'sentiment'
FEATURE_KEY = 'content'

def transformed_name(key):
    return key + '_xf'

def preprocessing_fn(inputs):
    outputs = {}
    
    # Content: SparseTensor -> dense -> squeeze -> lowercase
    content = tf.sparse.to_dense(inputs[FEATURE_KEY], default_value='')
    content = tf.squeeze(content, axis=1)
    outputs[transformed_name(FEATURE_KEY)] = tf.strings.lower(content)
    
    # Label: string SparseTensor -> dense -> squeeze -> convert to int
    label = tf.sparse.to_dense(inputs[LABEL_KEY], default_value='')
    label = tf.squeeze(label, axis=1)
    # Convert string label ke int: 'positif'->1, 'negatif'->0, 'netral'->2
    label_int = tf.cast(
        tf.where(tf.equal(label, 'positif'), 1,
        tf.where(tf.equal(label, 'negatif'), 0, 2)),
        tf.int64
    )
    outputs[transformed_name(LABEL_KEY)] = label_int
    
    return outputs
