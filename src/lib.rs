use npyz::{AutoSerialize, Deserialize, NpyFile, Order, WriterBuilder};
use rten_tensor::{Layout, Tensor, TensorView};
use std::fs::File;
use std::io;
use std::path::Path;

/// Serialize the given `TensorView` to the writer.
pub fn write_npy<T: Clone + AutoSerialize>(
    writer: impl io::Write,
    array: TensorView<T>,
) -> io::Result<()> {
    let shape = array.shape().iter().map(|x| *x as u64).collect::<Vec<_>>();

    let mut writer = npyz::WriteOptions::new()
        .default_dtype()
        .shape(&shape)
        .writer(writer)
        .begin_nd()?;
    writer.extend(array.iter())?;
    writer.finish()
}

/// Serialize the given `TensorView` to a file - this will create the file.
pub fn write_npy_to_file<T: Clone + AutoSerialize>(
    path: impl AsRef<Path>,
    array: TensorView<T>,
) -> io::Result<()> {
    let file = io::BufWriter::new(File::create(path)?);
    write_npy(file, array)
}

pub fn read_npy<T: Clone + Deserialize>(reader: impl io::Read) -> io::Result<Tensor<T>> {
    let reader = NpyFile::new(reader)?;
    let shape = reader
        .shape()
        .iter()
        .map(|x| *x as usize)
        .collect::<Vec<_>>();
    let order = reader.order();
    let data = reader
        .data()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;

    let values: io::Result<Vec<T>> = data.collect();
    let values = values?;

    if order == Order::C {
        let mut result = Tensor::from_vec(values);
        result.reshape(&shape);
        Ok(result)
    } else {
        todo!()
    }
}

pub fn read_npy_from_file<T: Clone + Deserialize>(path: impl AsRef<Path>) -> io::Result<Tensor<T>> {
    let file = io::BufReader::new(File::open(path)?);
    read_npy(file)
}
