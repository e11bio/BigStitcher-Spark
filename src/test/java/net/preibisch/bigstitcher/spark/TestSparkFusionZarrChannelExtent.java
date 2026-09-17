package net.preibisch.bigstitcher.spark;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;

import org.janelia.saalfeldlab.n5.DataBlock;
import org.janelia.saalfeldlab.n5.DataType;
import org.janelia.saalfeldlab.n5.DatasetAttributes;
import org.janelia.saalfeldlab.n5.N5Writer;
import org.janelia.saalfeldlab.n5.RawCompression;
import org.janelia.saalfeldlab.n5.imglib2.N5Utils;
import org.janelia.saalfeldlab.n5.zarr.N5ZarrWriter;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import net.imglib2.FinalInterval;
import net.imglib2.RandomAccessibleInterval;
import net.imglib2.img.array.ArrayImg;
import net.imglib2.img.array.ArrayImgs;
import net.imglib2.type.numeric.integer.UnsignedByteType;
import net.imglib2.view.Views;

/**
 * The s0 writer's C and T extent for a 5D OME-ZARR target.
 *
 * <p>For ZARR, {@link SparkFusion} writes every channel and timepoint into ONE 5D dataset
 * ({@code [x,y,z,c,t]}). Each s0 block goes out as
 * {@code N5Utils.saveBlock( image, n5, dataset, gridOffset )}: {@code gridOffset} carries the
 * channel and timepoint index, and {@code image} is the fused 3D block given two added dimensions.
 *
 * <p>{@code saveBlock} writes ONE CHUNK PER UNIT OF THE IMAGE'S EXTENT, starting at
 * {@code gridOffset}. The extent in C and T therefore has to be 1. It was {@code cIndex+1} and
 * {@code tIndex+1}, which made channel {@code c}'s pass write chunks at channel indices
 * {@code c..2c}: an N-channel render carried N-1 copies of its last channel outside the declared
 * shape at level 0. The in-shape data stayed correct, because a later pass never reaches an
 * earlier index.
 *
 * <p>These tests push the exact 5D view expression through the real {@code N5Utils.saveBlock}
 * into a real zarr dataset. Each fixed-extent test is paired with a control proving that the same
 * harness SEES the pre-fix extent write out of shape. If saveBlock ever became bounded, or
 * readBlock stopped seeing out-of-shape chunks, the controls go red and say that the fixed-extent
 * tests have stopped detecting anything.
 *
 * <p>Scope: this pins the writer contract. It does not reach the call site inside the Spark job,
 * so it cannot detect a revert of that line; that needs a check on a real render.
 *
 * <p>Ported from the e11bio fork's {@code TestSparkAffineFusionZarrChannelExtent} (JUnit 4, written
 * against {@code SparkAffineFusion}, which upstream renamed {@code SparkFusion}) to JUnit 5, the
 * engine this build runs: a JUnit 4 test beside {@code junit-jupiter-engine} alone is not run.
 */
public class TestSparkFusionZarrChannelExtent
{
	/** One chunk in x, y and z, so every position in C and T is exactly one chunk. */
	private static final int X = 16, Y = 16, Z = 8;

	private static final String DATASET = "s0";

	@TempDir
	Path tmp;

	/** The 5D block image as SparkFusion builds it for ZARR, with the C and T extent under test. */
	private static RandomAccessibleInterval< UnsignedByteType > blockImage5d(
			final RandomAccessibleInterval< UnsignedByteType > img,
			final long[] blockSize,
			final long extentC,
			final long extentT )
	{
		return Views.interval(
				Views.addDimension( Views.addDimension( img ) ),
				new FinalInterval( new long[] { blockSize[ 0 ], blockSize[ 1 ], blockSize[ 2 ], extentC, extentT } ) );
	}

	/** A distinct value per (channel, timepoint), so a chunk's owner can be read back from its bytes. */
	private static int value( final int c, final int t )
	{
		return 10 * ( c + 1 ) + t;
	}

	/**
	 * Write every (c, t) pass in the s0 loop's order (channel outer, timepoint inner), into a dataset
	 * declared as {@code [X, Y, Z, channels, timepoints]} with block size 1 in C and T.
	 */
	private N5Writer writeAllPasses( final int channels, final int timepoints, final boolean preFixExtent ) throws Exception
	{
		final File root = Files.createDirectory(
				tmp.resolve( ( preFixExtent ? "prefix" : "fixed" ) + "-c" + channels + "-t" + timepoints + ".zarr" ) ).toFile();
		final N5Writer n5 = new N5ZarrWriter( root.getAbsolutePath() );
		n5.createDataset(
				DATASET,
				new long[] { X, Y, Z, channels, timepoints },
				new int[] { X, Y, Z, 1, 1 },
				DataType.UINT8,
				new RawCompression() );

		// { offset, size, grid position } of the single block, as Grid.create returns it
		final long[][] gridBlock = { { 0, 0, 0 }, { X, Y, Z }, { 0, 0, 0 } };

		for ( int c = 0; c < channels; ++c )
			for ( int t = 0; t < timepoints; ++t )
			{
				final ArrayImg< UnsignedByteType, ? > img = ArrayImgs.unsignedBytes( X, Y, Z );
				final int v = value( c, t );
				img.forEach( p -> p.set( v ) );

				final long[] gridOffset = new long[] { gridBlock[ 2 ][ 0 ], gridBlock[ 2 ][ 1 ], gridBlock[ 2 ][ 2 ], c, t };
				final long extentC = preFixExtent ? c + 1 : 1;
				final long extentT = preFixExtent ? t + 1 : 1;

				N5Utils.saveBlock( blockImage5d( img, gridBlock[ 1 ], extentC, extentT ), n5, DATASET, gridOffset );
			}

		return n5;
	}

	/** The chunk at (c, t), or null if none was written. */
	private static byte[] chunk( final N5Writer n5, final long c, final long t )
	{
		final DatasetAttributes attributes = n5.getDatasetAttributes( DATASET );
		final DataBlock< ? > block = n5.readBlock( DATASET, attributes, 0, 0, 0, c, t );
		return block == null ? null : ( byte[] ) block.getData();
	}

	private static void assertHolds( final byte[] data, final int expected, final String what )
	{
		assertNotNull( data, what + " was not written" );
		assertEquals( X * Y * Z, data.length, what + ": wrong size" );
		for ( final byte b : data )
			assertEquals( expected, b & 0xff, what + " holds another pass's data" );
	}

	private static void assertInShapeDataIsRight( final N5Writer n5, final int channels, final int timepoints )
	{
		for ( int c = 0; c < channels; ++c )
			for ( int t = 0; t < timepoints; ++t )
				assertHolds( chunk( n5, c, t ), value( c, t ), "chunk (c=" + c + ", t=" + t + ")" );
	}

	// --- channels: the observed defect, a two-channel single-timepoint target -------------------------

	@Test
	public void fixedExtentWritesEveryChannelOnlyInsideTheDeclaredShape() throws Exception
	{
		final int channels = 2, timepoints = 1;
		final N5Writer n5 = writeAllPasses( channels, timepoints, false );

		assertInShapeDataIsRight( n5, channels, timepoints );
		assertNull( chunk( n5, channels, 0 ),
				"a chunk was written at channel index " + channels + ", outside the declared shape" );

		n5.close();
	}

	@Test
	public void controlPreFixExtentIsSeenWritingTheLastChannelOutsideTheShape() throws Exception
	{
		final int channels = 2, timepoints = 1;
		final N5Writer n5 = writeAllPasses( channels, timepoints, true );

		// channel 1's pass wrote channel indices 1..2, and nothing later overwrote index 2
		assertHolds( chunk( n5, channels, 0 ), value( channels - 1, 0 ),
				"the out-of-shape chunk at channel index " + channels );
		// no later pass reaches an earlier index, so the in-shape data is still right
		assertInShapeDataIsRight( n5, channels, timepoints );

		n5.close();
	}

	// --- timepoints: the same line fixes T too, and a single-timepoint target cannot show it ----------

	@Test
	public void fixedExtentWritesEveryTimepointOnlyInsideTheDeclaredShape() throws Exception
	{
		final int channels = 1, timepoints = 2;
		final N5Writer n5 = writeAllPasses( channels, timepoints, false );

		assertInShapeDataIsRight( n5, channels, timepoints );
		assertNull( chunk( n5, 0, timepoints ),
				"a chunk was written at timepoint index " + timepoints + ", outside the declared shape" );

		n5.close();
	}

	@Test
	public void controlPreFixExtentIsSeenWritingTheLastTimepointOutsideTheShape() throws Exception
	{
		final int channels = 1, timepoints = 2;
		final N5Writer n5 = writeAllPasses( channels, timepoints, true );

		assertHolds( chunk( n5, 0, timepoints ), value( 0, timepoints - 1 ),
				"the out-of-shape chunk at timepoint index " + timepoints );
		assertInShapeDataIsRight( n5, channels, timepoints );

		n5.close();
	}
}
